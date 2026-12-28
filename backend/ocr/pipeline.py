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

import numpy as np

from ..cv.cell_extractor import extract_cells
from ..solver.backtracking import Grid
from .cnn_digit_reader import CnnDigitReader


@dataclass
class Recognition:
    grid: Grid  # the givens, as the image shows them
    metadata: dict[str, Any]
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def givens(self) -> int:
        return sum(value != 0 for row in self.grid for value in row)


def recognize(reader: CnnDigitReader, warped: np.ndarray, size: int = 9) -> Recognition:
    """Read a warped size x size BGR grid (CELL_PX per cell)."""
    start = time.perf_counter()
    grid, metadata = reader.read(extract_cells(warped, size))
    return Recognition(grid, metadata, {"ocr_ms": (time.perf_counter() - start) * 1000.0})
