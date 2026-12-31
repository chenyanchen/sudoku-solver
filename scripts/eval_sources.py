"""How exactly images from sources the models never saw are read, one line per source.

    uv run python scripts/eval_sources.py --output-json before.json
    GRID_CNN_MODEL_PATH=... DIGIT_CNN_MODEL_PATH=... uv run python scripts/eval_sources.py --compare before.json

`exact` reads every image once. `steady` reads it again VIEWS times, a little turned,
scaled, brighter or darker and compressed, and gives the share read exactly: an image on the
edge counts in part, not as luck has it. The changes follow from the image's name, so two
models see the same ones, and --compare counts the images that got better or worse.
data/sources/README.md says what each source may be used for.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import SOURCES, SOURCE_IMAGES  # noqa: E402

CHOOSING = ("wicht", "lexski-val")  # lexski-test only on request: it reports what was chosen without it
CORNERS_OFF = 0.5  # of a cell: past it the misreads are the Grid CNN's


def changed(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The image as another photo or screenshot of the same grid might be; nothing of it is cut off."""
    h, w = image.shape[:2]
    top, bottom, left, right = (int(v) for v in rng.uniform(0.02, 0.08, 4) * [h, h, w, w])
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REPLICATE)
    h, w = image.shape[:2]
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5), 1)
    image = cv2.warpAffine(image, turn, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    scale = rng.uniform(0.75, 1.0)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = cv2.convertScaleAbs(image, alpha=rng.uniform(0.9, 1.1), beta=rng.uniform(-10, 10))
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])[1], 1)


def _load() -> None:
    from backend.api import routes
    from backend.cv.cage_cnn import CageCnn, DEFAULT_CAGE_CNN_MODEL
    from backend.cv.digit_cnn import DEFAULT_DIGIT_CNN_MODEL, DigitCnn
    from backend.cv.grid_cnn import GridCnn

    cv2.setNumThreads(1)  # one process per core
    routes._GRID_CNN = GridCnn(os.getenv("GRID_CNN_MODEL_PATH"), threads=1)
    routes._DIGIT_CNN = DigitCnn(os.getenv("DIGIT_CNN_MODEL_PATH", DEFAULT_DIGIT_CNN_MODEL), threads=1)
    routes._CAGE_CNN = CageCnn(Path(os.getenv("CAGE_CNN_MODEL_PATH", DEFAULT_CAGE_CNN_MODEL)), threads=1)


def score(job: tuple[str, str, dict, int]) -> dict:
    from backend.api.routes import _get_grid_cnn, fit_for_reading, read_image
    from backend.solver.backtracking import CLASSIC

    source, name, label, views = job
    truth = [[int(v) for v in row] for row in label["givens"]]
    image = cv2.imread(str(SOURCE_IMAGES / source / name))
    reading = read_image(image)
    exact = lambda r: r is not None and r.digits.grid == truth and r.rules == CLASSIC
    result = {"source": source, "image": name, "exact": exact(reading), "why": "", "wrong": []}
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    result["steady"] = float(np.mean([exact(read_image(changed(image, rng))) for _ in range(views)])) if views else None
    if result["exact"]:
        return result
    if reading is None or len(reading.digits.grid) != len(truth):
        return result | {"why": "grid not found" if reading is None else "size"}
    result["wrong"] = [[r, c, t, v] for r, row in enumerate(truth) for c, t in enumerate(row) if (v := reading.digits.grid[r][c]) != t]
    result["why"] = "digits" if result["wrong"] else "read as a variant"
    if "corners" in label:
        image = fit_for_reading(image)
        true = np.array(label["corners"]) * image.shape[1::-1]
        cell = np.linalg.norm(true - np.roll(true, 1, axis=0), axis=1).mean() / len(truth)
        off = np.linalg.norm(_get_grid_cnn().find(image).corners - true, axis=1).max() / cell
        result["corners_off"] = round(float(off), 2)
        if off > CORNERS_OFF:
            result["why"] = "corners"
    return result


def interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's 95 % interval of a share."""
    middle, half = hits / n + z * z / 2 / n, z * math.sqrt(hits / n * (1 - hits / n) / n + z * z / 4 / n / n)
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def chance(better: int, worse: int) -> float:
    """Of a split at least this uneven, were better and worse equally likely (two-sided sign test)."""
    n = better + worse
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n) if n else 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", nargs="+", default=CHOOSING, help=f"files of data/sources/ (default: {' '.join(CHOOSING)})")
    parser.add_argument("--views", type=int, default=8, help="changed copies per image; 0: only the image itself")
    parser.add_argument("--compare", type=Path, help="--output-json of another model on the same sources")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    jobs = [(source, name, label, args.views) for source in args.source
            for name, label in json.loads((SOURCES / f"{source}.json").read_text()).items()]
    with ProcessPoolExecutor(args.workers, initializer=_load) as pool:
        results = list(pool.map(score, jobs, chunksize=4))
    before = {(r["source"], r["image"]): r for r in json.loads(args.compare.read_text())} if args.compare else {}

    for source in args.source:
        rows = [r for r in results if r["source"] == source]
        hits, n = sum(r["exact"] for r in rows), len(rows)
        low, high = interval(hits, n)
        why = {w: sum(r["why"] == w for r in rows) for w in dict.fromkeys(r["why"] for r in rows if r["why"])}
        print(f"{source:13} exact {hits}/{n} = {hits / n:.1%} ({low:.0%}-{high:.0%})"
              + (f", steady {np.mean([r['steady'] for r in rows]):.1%}" if args.views else "") + f"; not exact: {why}")
        pairs = [(before[key], r) for r in rows if (key := (r["source"], r["image"])) in before]
        if pairs:
            better, worse = (sum(a["exact"] != b["exact"] and b["exact"] == up for a, b in pairs) for up in (True, False))
            print(f"{'':13} against {args.compare.name}: {better} images better, {worse} worse (by chance: {chance(better, worse):.2g})"
                  + (f", steady {np.mean([b['steady'] - a['steady'] for a, b in pairs]):+.1%}"
                     if args.views and pairs[0][0]["steady"] is not None else ""))
    if args.output_json:
        args.output_json.write_text(json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
