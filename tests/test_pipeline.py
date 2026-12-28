"""Tests for reading a warped grid. The solver has no part in it."""

import numpy as np
import pytest

from backend.cv.cell_extractor import extract_cells
from backend.ocr.cnn_digit_reader import CnnDigitReader
from backend.ocr.pipeline import recognize


class Session:
    """Answers with the logits given, after a look at the cells."""

    def __init__(self, logits):
        self.logits, self.cells = logits, None

    def run(self, names, inputs):
        (self.cells,) = inputs.values()
        return [self.logits]


def _reader(logits) -> CnnDigitReader:
    reader = CnnDigitReader.__new__(CnnDigitReader)
    reader._session, reader._input_name = Session(logits), "cells"
    reader._class_values, reader._model_version = list(range(logits.shape[1])), "test"
    return reader


@pytest.mark.parametrize("size", [9, 16])
def test_the_model_gets_the_pixels_of_every_cell_as_they_are(size):
    warped = np.random.default_rng(size).integers(0, 256, (50 * size, 50 * size, 3), np.uint8)
    logits = np.zeros((size * size, size + 1), np.float32)
    logits[:, 0] = 5
    logits[size + 4, 7] = 6  # row 2, column 5: a 7, hardly likelier than a blank
    reader = _reader(logits)

    result = recognize(reader, warped, size)

    cells = reader._session.cells
    assert cells.shape == (size * size, 48, 48, 3) and cells.dtype == np.uint8
    np.testing.assert_array_equal(cells[size + 4], warped[51:99, 201:249])
    assert result.grid[1][4] == 7 and result.givens == 1
    prediction = result.metadata["cell_predictions"][size + 4]
    assert (prediction["row"], prediction["col"], prediction["value"]) == (1, 4, 7)
    assert result.metadata["average_confidence"] == pytest.approx(prediction["confidence"]) and 0.7 < prediction["confidence"] < 0.75


def test_cells_of_a_grid_of_another_size_in_pixels():
    assert extract_cells(np.zeros((300, 300, 3), np.uint8)).shape == (81, 48, 48, 3)
