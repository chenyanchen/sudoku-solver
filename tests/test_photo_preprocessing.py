"""Lighting gradients must not turn empty photo cells into digits."""

import cv2
import numpy as np

from backend.ocr.pipeline import prepare_grid_for_ocr
from backend.cv.cell_extractor import clean_cell, extract_cells


def test_photo_lighting_gradient_stays_blank_but_preserves_digit():
    gray = np.tile(np.linspace(120, 240, 450, dtype=np.uint8), (450, 1))
    cv2.putText(gray, "5", (210, 239), cv2.FONT_HERSHEY_SIMPLEX, 1, 30, 2)
    board = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cells = [clean_cell(c) for c in extract_cells(prepare_grid_for_ocr(board))]
    assert max(np.mean(c < 128) for i, c in enumerate(cells) if i != 40) < 0.01
    assert 0.03 < np.mean(cells[40] < 128) < 0.3


def _grid(paper: int, ink: int) -> np.ndarray:
    """Thick lines and a 5 in the center cell, as BGR."""
    gray = np.full((450, 450), paper, np.uint8)
    for i in range(10):
        cv2.line(gray, (i * 50, 0), (i * 50, 449), ink, 7 if i % 3 == 0 else 2)
        cv2.line(gray, (0, i * 50), (449, i * 50), ink, 7 if i % 3 == 0 else 2)
    cv2.putText(gray, "5", (213, 238), cv2.FONT_HERSHEY_SIMPLEX, 1, ink, 3)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_ink_is_dark_on_a_dim_page_as_on_a_dark_theme():
    """A dim photo of a light page is as dark as a dark theme, but its ink is black."""
    for paper, ink in ((230, 20), (120, 10), (20, 230)):
        cells = extract_cells(prepare_grid_for_ocr(_grid(paper, ink)), margin=6)
        assert np.mean(cells[0] < 128) < 0.01, (paper, ink)  # empty cell: no ink
        assert 0.05 < np.mean(cells[40] < 128) < 0.4, (paper, ink)  # the digit
