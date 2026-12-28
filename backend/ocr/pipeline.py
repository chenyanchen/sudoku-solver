"""Warped grid → OCR → givens, shared by every entry point.

A reading is right when its givens are the ones in the image. Whether they have
a solution is the solver's question (`solve_givens`), asked afterwards: it does
not choose or change a reading. A puzzle can be printed ambiguous, and a player's
mistake makes a grid unsolvable, both read exactly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..cv.cell_extractor import CELL_PX, extract_cells
from ..solver.backtracking import Grid
from .cnn_digit_reader import CnnDigitReader

MIN_PUZZLE_GIVENS = 17  # no 9x9 puzzle with fewer has a unique solution

_CELL = 48  # cell side after the default 1px margin
# Median digit height / cell side is 0.48–0.69 across the training grids;
# screenshots with small fonts (~0.35–0.40) are read poorly until zoomed in.
_SMALL_DIGIT_HEIGHT = 0.45
_TRAIN_DIGIT_HEIGHT = 0.55
_ZOOMED_DIGIT_THRESHOLD = 0.3
# Pencil marks are about half as tall as the digits of their grid.
_PENCIL_MARK_HEIGHT = 0.6
# Below this blank probability a cell read as blank holds a digit in a font
# the CNN is unsure of; across the labeled grids every such cell was a digit.
_INKED_BLANK_PROB = 0.05


@dataclass
class Recognition:
    grid: Grid  # the givens, as the image shows them
    metadata: dict[str, Any]
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def givens(self) -> int:
        return sum(value != 0 for row in self.grid for value in row)


def prepare_grid_for_ocr(grid_img: np.ndarray) -> np.ndarray:
    """Binarize a warped grid against local lighting; returns BGR for cell extraction.

    A dark grid is inverted only if that leaves less ink: a dim photo of a
    light page is dark too, but inverted, its empty cells turn into ink.
    """
    gray = cv2.cvtColor(grid_img, cv2.COLOR_BGR2GRAY)
    binary = _binarize(gray)
    if np.mean(gray) <= 128:
        inverted = _binarize(cv2.bitwise_not(gray))
        if cv2.countNonZero(inverted) > cv2.countNonZero(binary):
            binary = inverted
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def _binarize(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8,
    )


def read_grid(reader: CnnDigitReader, warped: np.ndarray, size: int = 9) -> tuple[Grid, dict[str, Any]]:
    """The CNN's reading of a warped size x size grid."""
    cells, zoomed = ocr_cells(prepare_grid_for_ocr(warped), size)
    # Zoomed digits are outside the training distribution: accept lower confidence.
    return _fill_inked_blanks(*reader.recognize_grid_with_metadata(
        cells, threshold=_ZOOMED_DIGIT_THRESHOLD if zoomed else None,
    ))


def ocr_cells(ocr_grid: np.ndarray, size: int = 9) -> tuple[list[np.ndarray], bool]:
    """Cut size x size cells, zooming in when digits are smaller than in the training data.

    Returns (cells, zoomed). Training and inference must both use this.
    """
    heights = _digit_heights(ocr_grid, size)
    if len(heights) < 5:
        return extract_cells(ocr_grid, size=size), False
    # Where most cells hold pencil marks, their height is not the digits': it
    # zoomed in on the marks until they read as digits.
    digit = np.median(sorted(heights)[-MIN_PUZZLE_GIVENS:])
    height = float(np.median([h for h in heights if h >= _PENCIL_MARK_HEIGHT * digit]))
    if height / _CELL >= _SMALL_DIGIT_HEIGHT:
        return extract_cells(ocr_grid, size=size), False
    margin = round((CELL_PX - height / _TRAIN_DIGIT_HEIGHT) / 2)
    return extract_cells(ocr_grid, margin, size), True


def _digit_heights(ocr_grid: np.ndarray, size: int) -> list[int]:
    """Height of the tallest interior ink blob in each cell that has one."""
    gray = cv2.cvtColor(ocr_grid, cv2.COLOR_BGR2GRAY)
    heights = []
    for cell in extract_cells(gray, size=size):
        count, _, stats, _ = cv2.connectedComponentsWithStats((cell < 128).astype(np.uint8))
        tallest = max(
            (h for x, y, w, h, _ in stats[1:count]
             if x > 0 and y > 0 and x + w < _CELL and y + h < _CELL),  # skip grid-line fragments
            default=0,
        )
        if tallest >= _CELL * 0.2:
            heights.append(tallest)
    return heights


def recognize(reader: CnnDigitReader, warped: np.ndarray, size: int = 9) -> Recognition:
    """Read a warped size x size grid (CELL_PX per cell)."""
    start = time.perf_counter()
    grid, metadata = read_grid(reader, warped, size)
    return Recognition(grid, metadata, {"ocr_ms": (time.perf_counter() - start) * 1000.0})


def _fill_inked_blanks(
    grid: Grid, metadata: dict[str, Any],
) -> tuple[Grid, dict[str, Any]]:
    """Give blank-read cells with ink their top candidate, at that candidate's confidence."""
    grid = [row[:] for row in grid]
    predictions = []
    for pred in metadata["cell_predictions"]:
        if pred["value"] == 0 and pred["confidence"] < _INKED_BLANK_PROB and pred["candidates"]:
            digit, prob = pred["candidates"][0]
            grid[pred["row"]][pred["col"]] = digit
            pred = {**pred, "value": digit, "confidence": prob}
        predictions.append(pred)
    return grid, {**metadata, "cell_predictions": predictions}
