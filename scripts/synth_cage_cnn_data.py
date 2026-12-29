"""Render synthetic straightened grids for the Cage CNN: killer cages, jigsaw regions, and classic grids.

The Cage CNN sees a warped grid, so a grid is drawn flat, photographed, and
warped back with corners a little off, as the Grid CNN's are. Labels are what
the picture shows, by construction:

    <out>/images/cage-NNNNN.jpg   as warp_with_margin() gives them
    <out>/labels.json             name -> size, and one row of numbers per row of the grid for
                                  cages (one number per cage, -1 for none), regions, sums (0 for none)

Usage:
    uv run --extra ml python scripts/synth_cage_cnn_data.py --count 12000 --out data/assets/synth_cage_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.cage_cnn import warp_with_margin  # noqa: E402
from backend.solver.backtracking import BOXES  # noqa: E402
from scripts.synth_grid_cnn_data import Renderer, find_fonts  # noqa: E402

PAD = 0.7  # cells of page around the grid
# Hues that apps give to cages and regions.
LEAST_CONTRAST = 20  # between the colours of two neighbours, of 255 in the channel that differs most
PALETTE = [(226, 120, 110), (236, 170, 80), (214, 190, 60), (110, 190, 100), (80, 190, 190), (90, 150, 230),
           (150, 120, 220), (220, 120, 190), (150, 150, 150)]


def edges(ids: np.ndarray, inset: float):
    """The outline of each region of equal numbers (-1: none), `inset` inside it: x0, y0, x1, y1 in cells, number."""
    padded = np.pad(ids, 1, constant_values=-2)
    for (r, c), k in np.ndenumerate(ids):
        if k == -1:
            continue
        same = lambda dr, dc: padded[r + 1 + dr, c + 1 + dc] == k
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if same(dr, dc):
                continue
            ends = []
            for along in (-1, 1):
                ar, ac = (0, along) if dr else (along, 0)
                # An outer corner stops short, an inner one runs on to the neighbour's line.
                ends.append(inset if not same(ar, ac) else -inset if same(ar + dr, ac + dc) else 0)
            across = (r if dr else c) + 0.5 + (dr + dc) * (0.5 - inset)
            start, end = (c if dr else r) + ends[0], (c if dr else r) + 1 - ends[1]
            yield (start, across, end, across, k) if dr else (across, start, across, end, k)


def near(r: int, c: int, n: int) -> list[tuple[int, int]]:
    return [(a, b) for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= a < n and 0 <= b < n]


class CageRenderer(Renderer):
    def partition(self, n: int) -> np.ndarray:
        """Cages of 1 to 9 cells, mostly 2 to 4, that cover the grid."""
        ids, count = np.full((n, n), -1), 0
        for at in self.rng.permutation(n * n):
            cell = divmod(int(at), n)
            if ids[cell] != -1:
                continue
            cells = [cell]
            ids[cell] = count
            for _ in range(int(self.rng.choice(9, p=[0.05, 0.32, 0.3, 0.17, 0.08, 0.04, 0.02, 0.01, 0.01]))):
                free = [p for q in cells for p in near(*q, n) if ids[p] == -1]
                if not free:
                    break
                cells.append(free[self.rng.integers(len(free))])
                ids[cells[-1]] = count
            count += 1
        for (r, c), k in np.ndenumerate(ids):  # most cells left alone join a neighbour
            if (ids == k).sum() == 1 and self.p(0.75):
                other = near(r, c, n)[self.rng.integers(len(near(r, c, n)))]
                if (ids == ids[other]).sum() < min(n, 9):
                    ids[r, c] = ids[other]
        return ids

    def colouring(self, ids: np.ndarray, colours: int) -> dict[int, int]:
        """One of `colours` colours for each region, or of the rest of PALETTE where a neighbour has each of those."""
        n, chosen = len(ids), {}
        for k in self.rng.permutation(np.unique(ids[ids >= 0])):
            taken = {chosen.get(ids[p]) for q in zip(*np.nonzero(ids == k)) for p in near(*q, n) if ids[p] != k}
            free = [i for i in range(colours) if i not in taken]
            free = free or [i for i in range(len(PALETTE)) if i not in taken] or [0]
            chosen[int(k)] = free[self.rng.integers(len(free))]
        return chosen

    def distinct(self, shown) -> list:
        """Hues for PALETTE's places that can be told apart; `shown` gives a hue as it is drawn."""
        hues = []
        for _ in range(400):
            hue = self.color(PALETTE[self.rng.integers(len(PALETTE))], 45)
            if all(max(abs(a - b) for a, b in zip(shown(hue), shown(other))) >= LEAST_CONTRAST for other in hues):
                hues.append(hue)
            if len(hues) == len(PALETTE):
                break
        return hues + [self.color(p, 0) for p in PALETTE[len(hues):]]

    def dashed(self, dr: ImageDraw.ImageDraw, seg, colour, width: int, dash: float, gap: float) -> None:
        """A line of dashes, or a whole one if they have no gap."""
        x0, y0, x1, y1 = seg
        if not gap:
            dr.line(seg, fill=colour, width=width)
            return
        length = abs(x1 - x0) + abs(y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        t = 0.0 if self.p(0.5) else -dash * self.u(0, 1)
        while t < length:
            a, b = max(t, 0.0), min(t + dash, length)
            if b > a:
                dr.line([x0 + ux * a, y0 + uy * a, x0 + ux * b, y0 + uy * b], fill=colour, width=width)
            t += dash + gap

    def grid(self) -> tuple[np.ndarray, dict]:
        """A flat grid (RGB, PAD cells of page around it) and its labels; self.cell is its pixels per cell."""
        r = self.rng
        n = int(r.choice([9, 6], p=[0.85, 0.15]))
        bh, bw = BOXES[n]
        kind = r.choice(["killer", "jigsaw", "both", "classic"], p=[0.5, 0.15, 0.05, 0.3])
        cages = self.partition(n) if kind in ("killer", "both") else np.full((n, n), -1)
        regions = np.add.outer(np.arange(n) // bh * (n // bw), np.arange(n) // bw)
        if kind in ("jigsaw", "both"):
            regions = self.jigsaw(n, bw, bh)
        plain = kind in ("killer", "classic") and self.p(0.06)  # shows no boxes: they are the player's to know
        filled = np.zeros((n, n), bool)
        if (cages >= 0).any() and self.p(0.25):  # cages not drawn: filled in, or never there
            done = r.choice(np.unique(cages), int(r.integers(1, 5)), replace=False)
            gone = np.isin(cages, done)
            if self.p(0.7):
                filled |= gone
            cages[gone] = -1

        cell = self.cell = int(np.exp(self.u(np.log(75), np.log(190))))
        st = self.style()
        paper, ink = st["paper"], st["ink"]
        mix = lambda a, over=ink, under=paper: tuple(int(o * a + u * (1 - a)) for o, u in zip(over, under))
        side = int((n + 2 * PAD) * cell)
        page = paper if self.p(0.6) else self.color((128, 128, 128), 120)
        img = Image.new("RGB", (side, side), page)
        dr = ImageDraw.Draw(img)
        at = lambda v: (v + PAD) * cell
        fill = {p: paper for p in np.ndindex(n, n)}

        # Cells' colours: boxes, regions or cages, then what the player has selected.
        hues = [self.color(PALETTE[i], 25) for i in r.permutation(len(PALETTE))]
        cage_fill = kind == "killer" and self.p(0.35)
        ids = cages if cage_fill else regions
        if cage_fill or (kind in ("jigsaw", "both") and self.p(0.55)):
            strength, count = self.u(0.25 if cage_fill else 0.12, 0.65), int(r.integers(4, len(hues) + 1))
            if cage_fill:  # nothing else may tell the cages apart
                hues = self.distinct(lambda hue: mix(strength, hue))
            colour_of = self.colouring(ids, count)
            for p, k in np.ndenumerate(ids):
                fill[p] = mix(strength, hues[colour_of[int(k)]]) if k >= 0 else paper
        elif not plain and self.p(0.2):
            shade = mix(self.u(0.05, 0.18))
            for a, b in fill:
                if (a // bh + b // bw) % 2 == 0:
                    fill[a, b] = shade
        if self.p(0.4):
            sr, sc = (int(v) for v in r.integers(n, size=2))
            box = -1 if plain else regions[sr, sc]
            tint = self.color((120, 160, 220), 40) if self.p(0.6) else ink
            weak, strong = self.u(0.05, 0.2), self.u(0.2, 1.0)
            for a, b in fill:
                if a == sr or b == sc or regions[a, b] == box:
                    fill[a, b] = mix(weak, tint, fill[a, b])
            fill[sr, sc] = mix(strong, tint, fill[sr, sc])
        for (a, b), colour in fill.items():
            dr.rectangle([at(b), at(a), at(b + 1), at(a + 1)], fill=colour)

        glow = kind == "jigsaw" and self.p(0.2)
        if glow:
            colour_of, depth = self.colouring(regions, len(hues)), self.u(0.08, 0.2)
            for step in range(8, 0, -1):
                inset = depth * step / 8
                for x0, y0, x1, y1, k in edges(regions, inset):
                    dr.line([at(x0), at(y0), at(x1), at(y1)], fill=mix(1 - step / 9, hues[colour_of[int(k)]]),
                            width=int(depth * cell / 8) + 2)

        thin = cell * self.u(0.01, 0.035)
        bold = thin * self.u(1.5, 4)
        soft = mix(self.u(0.12, 0.6)) if self.p(0.55) else ink
        dots = (cell * self.u(0.03, 0.12), cell * self.u(0.03, 0.1)) if self.p(0.08) else (0.0, 0.0)
        for k in range(1, n):
            self.dashed(dr, (at(k), at(0), at(k), at(n)), soft, max(1, round(thin)), *dots)
            self.dashed(dr, (at(0), at(k), at(n), at(k)), soft, max(1, round(thin)), *dots)
        if plain:
            regions = np.zeros((n, n), int)
        for x0, y0, x1, y1, _ in edges(regions, 0):
            dr.line([at(x0), at(y0), at(x1), at(y1)], fill=ink, width=max(1, round(bold)))
        dr.rectangle([at(0), at(0), at(n), at(n)], outline=ink, width=max(1, round(bold * self.u(1, 1.6))))

        # Cages: lines inside them, coloured cells, or both.
        lines = (cages >= 0).any() and (not cage_fill or self.p(0.4))
        inset = self.u(0.03, 0.12)
        cage_ink = ink if self.p(0.4) else mix(self.u(0.55, 1)) if self.p(0.5) else self.color((90, 90, 90), 40)
        if lines:
            style = r.choice(["dashes", "dots", "ticks", "solid"], p=[0.6, 0.15, 0.17, 0.08])
            width = cell * (self.u(0.04, 0.08) if style == "ticks" else self.u(0.01, 0.035))
            dash, gap = {"dashes": (self.u(0.05, 0.14), self.u(0.02, 0.09)), "dots": (0.02, self.u(0.02, 0.05)),
                         "ticks": (self.u(0.015, 0.03), self.u(0.02, 0.05)), "solid": (0.0, 0.0)}[style]
            coloured = self.p(0.3) or style == "ticks" and self.p(0.7)
            colour_of = self.colouring(cages, len(hues))
            contrast = lambda hue: max(abs(a - b) for a, b in zip(hue, paper))
            line_hues = [hue if contrast(hue) >= 3 * LEAST_CONTRAST else mix(0.5, ink, hue) for hue in hues]
            for x0, y0, x1, y1, k in edges(cages, inset):
                self.dashed(dr, (at(x0), at(y0), at(x1), at(y1)), line_hues[colour_of[int(k)]] if coloured else cage_ink,
                            max(1, round(width)), dash * cell, gap * cell)

        # Digits, and pencil marks: small numbers that are no sums.
        path = self.fonts[r.integers(len(self.fonts))]
        font = self.font(int(cell * self.u(0.45, 0.8)), path)
        mark = self.font(int(cell * self.u(0.17, 0.27)), path)
        density = self.u(0, 0.5) if (cages >= 0).any() else self.u(0.15, 0.85)
        marks = self.u(0.05, 0.6) if self.p(0.3) else 0.0
        entered, given = self.color((50, 100, 200), 50), ink if self.p(0.6) else self.color((25, 25, 25), 20)
        if st["dark"]:
            given = ink
        for a, b in fill:
            if filled[a, b] or r.random() < density:
                dr.text((at(b + 0.5), at(a + 0.5 + self.u(-0.01, 0.05))), str(r.integers(1, n + 1)), font=font,
                        fill=entered if r.random() < 0.2 else given, anchor="mm")
            elif r.random() < marks:
                for m in r.choice(n, int(r.integers(1, 6)), replace=False):
                    x, y = b + 0.5 + (m % 3 - 1) * 0.29, a + 0.5 + (m // 3 - (1 if n == 9 else 0.5)) * 0.29
                    dr.text((at(x), at(y)), str(m + 1), font=mark, fill=mix(0.8), anchor="mm")

        # Sums, in each cage's first cell; some apps put them on a disc over the lines.
        sums = np.zeros((n, n), int)
        if (cages >= 0).any():
            self.sum_height = int(cell * self.u(0.19, 0.32))
            small = self.font(self.sum_height, path if self.p(0.5) else None)
            back = r.choice(["none", "cell", "disc"], p=[0.5, 0.3, 0.2])
            ox, oy = (self.u(0.02 if back == "none" else -0.08, 0.12) for _ in "xy")
            drawn = set()
            real = self.p(0.5)
            for (a, b), k in np.ndenumerate(cages):
                if k < 0 or k in drawn:
                    continue
                drawn.add(k)
                size = min(int((cages == k).sum()), n)
                value = int(r.choice(n, size, replace=False).sum() + size) if real else int(r.integers(1, n * (n + 1) // 2 + 1))
                sums[a, b] = value
                left, top, right, bottom = dr.textbbox((0, 0), str(value), font=small)
                x, y = at(b + ox), at(a + oy)
                w, h = right - left, bottom - top
                if back == "disc":
                    rad = max(w, h) * 0.62
                    dr.ellipse([x + w / 2 - rad, y + h / 2 - rad, x + w / 2 + rad, y + h / 2 + rad], fill=paper)
                elif back == "cell":
                    m = cell * 0.02
                    dr.rectangle([x - m, y - m, x + w + m, y + h + m], fill=fill[a, b])
                dr.text((x - left, y - top), str(value), font=small, fill=given if self.p(0.98) else entered)
        labels = {"size": n, "cages": cages.tolist(), "regions": regions.tolist(), "sums": sums.tolist()}
        return np.asarray(img), labels

    def sample(self) -> tuple[np.ndarray, dict]:
        """(RGB image, labels): the grid drawn, photographed and straightened."""
        img, labels = self.grid()
        n, cell, r = labels["size"], self.cell, self.rng
        photo = self.p(0.5)
        h, w = img.shape[:2]
        if photo and self.p(0.4):  # bent paper, a curved screen: lines off by a part of a cell
            field = cv2.resize(r.normal(0, self.u(0.01, 0.06) * cell, (3, 3, 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            img = cv2.remap(img, xx + field[..., 0], yy + field[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        least, self.max_blur = 26, 2.0  # pixels per cell when the picture was taken
        if np.any(labels["sums"]):  # smaller or more blurred, and nobody could read them
            least, self.max_blur = 12 * cell / self.sum_height, 1.2
        scale = min(1.0, self.u(least, 190) / cell)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img = self.photometric(img, photo)
        _, data = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(50, 97))])
        img = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        off = r.normal(0, 0.12 if self.p(0.1) else 0.03, (4, 2))  # corners, in cells
        corners = (np.array([[0, 0], [n, 0], [n, n], [0, n]]) + PAD + off) * cell * scale
        return warp_with_margin(img, corners, n), labels


def _render(seed: int, indices: range, out: Path, font_dirs: list[Path]) -> dict:
    """Write images `indices` and return their labels; each depends on (seed, index) only."""
    cv2.setNumThreads(1)
    fonts, labels = find_fonts(extra_dirs=font_dirs), {}
    for i in indices:
        img, labels_i = CageRenderer(np.random.default_rng([seed, i]), fonts).sample()
        name = f"cage-{i:05d}.jpg"
        cv2.imwrite(str(out / "images" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        labels[name] = labels_i
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "synth_cage")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fonts", type=Path, action="append", default=[], help="Extra directories with fonts")
    args = parser.parse_args()

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    parts = [range(i, min(i + 100, args.count)) for i in range(0, args.count, 100)]
    labels: dict = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(_render, [args.seed] * len(parts), parts, [args.out] * len(parts), [args.fonts] * len(parts)):
            labels |= part
    (args.out / "labels.json").write_text(json.dumps(labels))
    print(f"{len(labels)} grids -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
