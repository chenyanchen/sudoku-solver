"""Cage CNN: the cages, their sums and the regions that a grid shows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..solver.backtracking import CLASSIC, Cage, Rules
from .cage_cnn_arch import MARGIN, PX

DEFAULT_CAGE_CNN_MODEL = Path(__file__).resolve().parents[2] / "models" / "releases" / "sudoku_cage_cnn.onnx"
# The share of its lines by which a classic grid may differ from one without cages and with the usual boxes.
# A jigsaw differs from the boxes in a fifth of them at the least, and in more than a third as a rule.
NEARLY = 0.15


def warp_with_margin(image: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    """The straightened grid with MARGIN pixels around it, PX per cell: what the Cage CNN sees, in training and in use.

    An image with larger cells is shrunk first. Picking one pixel in three breaks
    up the small digits of a photo, and others with every shift of the corners.
    """
    corners = np.asarray(corners, np.float64)
    scale = PX * size / np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).max()
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        corners = (corners + 0.5) * scale - 0.5
    a, b = MARGIN, MARGIN + PX * size
    matrix = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[a, a], [b, a], [b, b], [a, b]]))
    return cv2.warpPerspective(image, matrix, (a + b, a + b), borderMode=cv2.BORDER_REPLICATE)


class CageCnn:
    def __init__(self, path: Path, threads: int = 0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = threads  # 0: one per core
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def read(self, image: np.ndarray, corners: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        """(4, size, size) bool lines to the right and below each cell (BORDERS), (size, size) sums, 0 for none."""
        borders, sums = self.session.run(None, {"grids": warp_with_margin(image, corners, size)[None]})
        lines = borders[0] > 0
        lines[[0, 2], :, -1] = lines[[1, 3], -1, :] = True  # the grid's edge
        return lines, sums[0].argmax(0)


def lines_around(area_of: np.ndarray) -> np.ndarray:
    """(2, size, size) bool lines to the right and below each cell, where another area begins or the grid ends."""
    lines = np.ones((2, *area_of.shape), bool)
    lines[0, :, :-1] = area_of[:, :-1] != area_of[:, 1:]
    lines[1, :-1] = area_of[:-1] != area_of[1:]
    return lines


def _areas(right: np.ndarray, below: np.ndarray) -> tuple[list[list[tuple[int, int]]], bool]:
    """The areas that lines enclose, by their first cells, and whether every line goes between two of them."""
    size = len(right)
    area = np.full((size, size), -1)
    areas: list[list[tuple[int, int]]] = []
    for first in np.ndindex(size, size):
        if area[first] >= 0:
            continue
        cells = [first]
        area[first] = len(areas)
        for r, c in cells:  # grows while it is walked
            for near, line in (((r, c + 1), right[r, c]), ((r + 1, c), below[r, c]),
                               ((r, c - 1), c == 0 or right[r, c - 1]), ((r - 1, c), r == 0 or below[r - 1, c])):
                if not line and area[near] < 0:
                    area[near] = len(areas)
                    cells.append(near)
        areas.append(sorted(cells))
    return areas, bool((lines_around(area) == [right, below]).all())


def _nearly(lines: np.ndarray, area_of: np.ndarray) -> bool:
    size = len(area_of)
    return (lines != lines_around(area_of)).sum() <= NEARLY * 2 * size * (size - 1)


def rules_shown(lines: np.ndarray, sums: np.ndarray) -> Rules | None:
    """The rules that the lines and sums of CageCnn.read() show; None if they do not fit together.

    Whether a grid has cages, and regions other than the boxes, is judged by all
    its lines together: a few stray ones in a grid that otherwise has none are
    noise. Where there are cages or regions, nothing is mended. An area without
    a sum is no cage: some apps stop drawing one that is filled in. A grid
    without lines for regions has the usual boxes. Whether the sums add up is
    not asked.
    """
    size = len(sums)
    boxes = np.array(CLASSIC.region_of(size))
    cages, closed = _areas(*lines[:2])
    if len(cages) == 1 and _nearly(lines[:2], np.zeros_like(boxes)):
        cages = []
    elif not closed:
        return None
    regions, closed = _areas(*lines[2:])
    if not closed or len(regions) > 1 and any(len(cells) != size for cells in regions):
        if not _nearly(lines[2:], boxes):
            return None
        regions = []
    found = []
    for cells in cages:
        shown = [int(sums[cell]) for cell in cells if sums[cell]]
        if len(shown) > 1 or shown and len(cells) > size:
            return None
        if shown:
            found.append(Cage(tuple(cells), shown[0]))
    region_of = np.zeros_like(boxes)
    for k, cells in enumerate(regions):
        region_of[tuple(zip(*cells))] = k
    usual = len(regions) < 2 or np.array_equal(region_of, boxes)
    return Rules(tuple(found), None if usual else tuple(map(tuple, region_of.tolist())))
