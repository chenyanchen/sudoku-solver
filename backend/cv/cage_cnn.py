"""Cage CNN: the cages, their sums and the regions that a grid shows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..solver.backtracking import CLASSIC, Cage, Rules
from .cage_cnn_arch import MARGIN, PX

DEFAULT_CAGE_CNN_MODEL = Path(__file__).resolve().parents[2] / "models" / "releases" / "sudoku_cage_cnn.onnx"


def warp_with_margin(image: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    """The straightened grid with MARGIN pixels around it, PX per cell: what the Cage CNN sees, in training and in use."""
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


def _areas(right: np.ndarray, below: np.ndarray) -> list[list[tuple[int, int]]] | None:
    """The areas that lines enclose, by their first cells; None if a line ends inside one."""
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
    inside = (right[:, :-1] & (area[:, :-1] == area[:, 1:])).any() or (below[:-1] & (area[:-1] == area[1:])).any()
    return None if inside else areas


def rules_shown(lines: np.ndarray, sums: np.ndarray) -> Rules | None:
    """The rules that the lines and sums of CageCnn.read() show; None if they do not fit together.

    An area without a sum is no cage: some apps stop drawing one that is filled
    in. A grid without lines for regions has the usual boxes. Nothing is mended
    here, and whether the sums add up is not asked.
    """
    size = len(sums)
    cages, regions = _areas(*lines[:2]), _areas(*lines[2:])
    if cages is None or regions is None or len(regions) > 1 and any(len(cells) != size for cells in regions):
        return None
    found = []
    for cells in cages:
        shown = [int(sums[cell]) for cell in cells if sums[cell]]
        if len(shown) > 1 or shown and len(cells) > size:
            return None
        if shown:
            found.append(Cage(tuple(cells), shown[0]))
    region_of = [[0] * size for _ in range(size)]
    for k, cells in enumerate(regions):
        for r, c in cells:
            region_of[r][c] = k
    regions_shown = tuple(map(tuple, region_of))
    return Rules(tuple(found), None if len(regions) == 1 or regions_shown == CLASSIC.region_of(size) else regions_shown)
