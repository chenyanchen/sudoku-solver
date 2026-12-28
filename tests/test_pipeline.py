"""Tests for reading a warped grid. The solver has no part in it."""

from backend.ocr.pipeline import _fill_inked_blanks


def _grid_with_digits(scale):
    import cv2
    import numpy as np

    img = np.full((450, 450, 3), 255, np.uint8)
    for r in range(9):
        for c in range(9):
            if (r + c) % 3 == 0:
                org = (c * 50 + 25 - int(10 * scale), r * 50 + 25 + int(12 * scale))
                cv2.putText(img, "8", org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2)
    return img


def test_ocr_cells_zooms_only_when_digits_are_small():
    from backend.ocr.pipeline import ocr_cells

    normal, zoomed = ocr_cells(_grid_with_digits(1.0))
    assert not zoomed and normal[0].shape[:2] == (48, 48)

    small, zoomed = ocr_cells(_grid_with_digits(0.6))
    assert zoomed and small[0].shape[0] < 48


def test_pencil_marks_do_not_count_as_small_digits():
    import cv2

    from backend.ocr.pipeline import ocr_cells

    img = _grid_with_digits(1.0)
    for r in range(9):
        for c in range(9):
            if (r + c) % 3 != 0:
                cv2.putText(img, "5", (c * 50 + 20, r * 50 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cells, zoomed = ocr_cells(img)
    assert not zoomed and cells[0].shape[:2] == (48, 48)


def test_a_cell_that_is_surely_not_blank_gets_its_top_candidate():
    """Digits in a font the CNN is unsure of are read as blank, but surely are not."""
    def cell(col, confidence):
        return {"index": col, "row": 0, "col": col, "value": 0, "confidence": confidence,
                "candidates": [[7, 0.4], [1, 0.3]]}

    grid, metadata = _fill_inked_blanks([[0, 0]], {"cell_predictions": [cell(0, 0.01), cell(1, 0.44)]})

    assert grid == [[7, 0]]
    assert [(p["value"], p["confidence"]) for p in metadata["cell_predictions"]] == [(7, 0.4), (0, 0.44)]
