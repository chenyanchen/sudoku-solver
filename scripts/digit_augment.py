"""Augmentation of whole warped grids for Digit CNN training.

What one photo or screen does to a grid it does to all its cells: light, blur,
colours, font size, corners a little off. So a grid is changed as a whole, then
single cells get what happens to single cells: highlights, rings, pointers.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.cv.cell_extractor import CELL_PX, extract_cells

PAD = 25  # pixels of surroundings kept around a warped grid, for corners that are off
IGNORED = -100  # label of a cell too covered to tell (torch's ignore_index)
CORNER_JITTER = 0.015  # of the grid's side: about what the Corner CNN is off


@dataclass
class GridSample:
    warp: np.ndarray  # BGR, CELL_PX per cell plus PAD on each side
    labels: np.ndarray  # (size, size) givens, 0 for blank
    source: str  # the givens: images of one puzzle share a split


def padded_warp(image: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    """The grid as warp_grid gives it, with PAD pixels of what is around it."""
    n = CELL_PX * size
    target = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]]) + PAD
    matrix = cv2.getPerspectiveTransform(np.float32(corners), target)
    return cv2.warpPerspective(image, matrix, (n + 2 * PAD, n + 2 * PAD), borderMode=cv2.BORDER_REPLICATE)


def cells_of(sample: GridSample) -> np.ndarray:
    """The cells unchanged, as in use."""
    return extract_cells(sample.warp[PAD:-PAD, PAD:-PAD], len(sample.labels))


def augmented(sample: GridSample, other: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(cells, labels) of a changed copy; `other` is any image to cover part of the grid with."""
    size = len(sample.labels)
    labels = sample.labels.astype(np.int64).copy()
    grid = _corners_off(sample.warp, rng) if rng.random() < 0.8 else sample.warp[PAD:-PAD, PAD:-PAD].copy()
    if rng.random() < 0.12:
        labels = _cover(grid, labels, other, rng)
    grid = _photographed(grid, rng)
    if rng.random() < 0.15:
        _highlight(grid, size, rng)
    cells = extract_cells(grid, size).copy()
    if rng.random() < 0.2:
        cells = _smaller_font(cells, rng)
    if rng.random() < 0.3:
        _mark_cells(cells, labels.ravel(), rng)
    return cells, labels.ravel()


def _corners_off(warp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = warp.shape[0] - 2 * PAD
    corners = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
    moved = corners + PAD + rng.uniform(-CORNER_JITTER, CORNER_JITTER, (4, 2)) * n
    return cv2.warpPerspective(warp, cv2.getPerspectiveTransform(np.float32(moved), corners), (n, n),
                               borderMode=cv2.BORDER_REPLICATE)


def _cover(grid: np.ndarray, labels: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A window, a finger or a sticker over part of the grid, more often at its edge."""
    n = grid.shape[0]
    w, h = (int(v) for v in rng.uniform(0.5, 3.5, 2) * CELL_PX)
    x, y = int(rng.integers(-w // 2, n - w // 2)), int(rng.integers(-h // 2, n - h // 2))
    place = rng.random()
    if place < 0.6:
        x = int(rng.choice([rng.integers(-w // 2, 1), rng.integers(n - w, n - w // 2)]))
    if place < 0.3:  # over a corner, where phones put a floating window: often a part of one cell only
        x, y = (int(rng.choice([rng.integers(-v + 8, 1), rng.integers(n - v, n - 8)])) for v in (w, h))
    # Never at the grid's own scale: a digit in the window must not look like one of the grid.
    side = int(np.clip(max(w, h) * rng.choice([rng.uniform(0.1, 0.35), rng.uniform(2.5, 5)]), 8, min(other.shape[:2])))
    oy, ox = int(rng.integers(0, other.shape[0] - side + 1)), int(rng.integers(0, other.shape[1] - side + 1))
    window = cv2.resize(other[oy : oy + side, ox : ox + side], (w, h), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.4:
        window = cv2.GaussianBlur(window, (0, 0), rng.uniform(1, 6))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, n), min(y + h, n)
    grid[y0:y1, x0:x1] = window[y0 - y : y1 - y, x0 - x : x1 - x]
    covered = np.zeros((n, n), np.float32)
    covered[y0:y1, x0:x1] = 1
    digit = covered.reshape(len(labels), CELL_PX, len(labels), CELL_PX)[:, 9:41, :, 13:37].mean((1, 3))
    return np.where((labels == 0) | (digit < 0.45), labels, np.where(digit > 0.65, 0, IGNORED))


def _photographed(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Another theme, light, focus and file quality for the whole grid."""
    n = x.shape[0]
    x = cv2.transform(x, _colours(x, rng))
    if rng.random() < 0.2:  # light from one side
        across, down = (np.linspace(*rng.uniform(0.25, 0.5, 2), n, dtype=np.float32) for _ in range(2))
        x = cv2.multiply(x, cv2.merge([across[None] + down[:, None]] * 3), dtype=cv2.CV_8U)
    blur = rng.random()
    if blur < 0.2:
        small = round(n * rng.uniform(0.35, 0.8))
        x = cv2.resize(cv2.resize(x, (small, small), interpolation=cv2.INTER_AREA), (n, n))
    elif blur < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.8))
    elif blur < 0.5:  # a hand that moved
        length, angle = int(rng.integers(3, 9)), rng.uniform(0, np.pi)
        kernel = np.zeros((9, 9), np.float32)
        dx, dy = np.cos(angle) * length / 2, np.sin(angle) * length / 2
        cv2.line(kernel, (round(4 - dx), round(4 - dy)), (round(4 + dx), round(4 + dy)), 1.0)
        x = cv2.filter2D(x, -1, kernel / kernel.sum())
    if rng.random() < 0.25:
        top, left = rng.integers(0, _NOISE.shape[0] - n, 2)
        noise = _NOISE[top : top + n, left : left + n]
        x = cv2.scaleAdd(noise, rng.uniform(2, 12), x.astype(np.float32))
        x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 75))])[1], 1)
    return x


# Drawing fresh noise for each grid took longer than everything else together.
_NOISE = np.random.default_rng(0).standard_normal((1100, 1100, 3), np.float32)


def _colours(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One 3x4 colour matrix: channels swapped, inverted, tinted, contrast and brightness changed."""
    m = np.hstack([np.eye(3), np.zeros((3, 1))])
    if rng.random() < 0.25:
        m = m[rng.permutation(3)]
    if rng.random() < 0.3:
        m = -m
        m[:, 3] += 255
    if rng.random() < 0.2:
        m *= rng.uniform(0.5, 1, (3, 1))
    if rng.random() < 0.6:
        contrast, mean = rng.uniform(0.35, 1.25), np.mean(m[:, :3] @ cv2.mean(x)[:3] + m[:, 3])
        m *= contrast
        m[:, 3] += mean * (1 - contrast) + rng.uniform(-40, 40)
    return m


def _highlight(grid: np.ndarray, size: int, rng: np.random.Generator) -> None:
    """Colour the row, column and box of a cell, or some cells, as apps do."""
    on = np.zeros((size, size), bool)
    if rng.random() < 0.6:
        row, col, box = *rng.integers(0, size, 2), round(size**0.5)
        on[row], on[:, col] = True, True
        on[row // box * box : row // box * box + box, col // box * box : col // box * box + box] = True
    else:
        on = rng.random((size, size)) < rng.uniform(0.1, 0.6)
    mask = np.kron(on, np.ones((CELL_PX, CELL_PX), bool))
    alpha = rng.uniform(0.15, 0.6)
    grid[mask] = (grid[mask] * (1 - alpha) + rng.uniform(0, 255, 3) * alpha).astype(np.uint8)


def _smaller_font(cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same layout with everything in the cells smaller, pencil marks too."""
    n = cells.shape[1]
    side = int(rng.integers(round(n * 0.55), round(n * 0.9)))
    before = (n - side) // 2
    after = n - side - before
    return np.stack([
        cv2.copyMakeBorder(cv2.resize(cell[4:-4, 4:-4], (side, side), interpolation=cv2.INTER_AREA),
                           before, after, before, after, cv2.BORDER_REPLICATE)
        for cell in cells
    ])


def _mark_cells(cells: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> None:
    """A game's ring around a digit, or a mouse pointer in a blank cell."""
    n = cells.shape[1]
    for i in rng.choice(len(cells), int(rng.integers(1, 5)), replace=False):
        cell = np.ascontiguousarray(cells[i])
        colour = [int(v) for v in rng.integers(0, 256, 3)]
        cx, cy = (int(v) for v in rng.integers(n // 4, 3 * n // 4, 2))
        if labels[i] != 0 or rng.random() < 0.4:
            centre = tuple(round(n / 2 + v) for v in rng.uniform(-2, 2, 2))
            cv2.circle(cell, centre, round(n * rng.uniform(0.38, 0.49)), colour, int(rng.integers(1, 5)), cv2.LINE_AA)
        elif rng.random() < 0.5:  # arrow
            shape = np.array([[0, 0], [0, 14], [3, 11], [6, 17], [8, 16], [5, 10], [10, 10]]) * rng.uniform(0.5, 1.2)
            cv2.fillPoly(cell, [(shape + [cx - 4, cy - 8]).astype(np.int32)], colour, cv2.LINE_AA)
        else:  # text cursor: a thin stem with wide, open ends
            half = int(rng.integers(5, 10))
            cv2.line(cell, (cx, cy - half), (cx, cy + half), colour, 1, cv2.LINE_AA)
            for end in (cy - half, cy + half):
                cv2.line(cell, (cx - 3, end), (cx - 1, end), colour, 1, cv2.LINE_AA)
                cv2.line(cell, (cx + 1, end), (cx + 3, end), colour, 1, cv2.LINE_AA)
        cells[i] = cell
