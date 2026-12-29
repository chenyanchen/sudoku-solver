"""Cage CNN: the cages, their sums and the regions that a grid shows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .cage_cnn_arch import MARGIN, PX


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
