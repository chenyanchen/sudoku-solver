"""Tests for the Digit CNN's reader."""

from pathlib import Path

import numpy as np
import pytest

from backend.cv.digit_cnn import DigitCnn
from backend.solver.backtracking import is_valid_placement


def test_a_missing_model_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        DigitCnn(model_path=tmp_path / "missing.onnx")


def test_is_valid_placement_checks_row_col_box():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = 7
    grid[1][1] = 7

    assert is_valid_placement(grid, 0, 2, 7) is False  # row conflict
    assert is_valid_placement(grid, 2, 0, 7) is False  # col conflict
    assert is_valid_placement(grid, 2, 2, 7) is False  # box conflict
    assert is_valid_placement(grid, 4, 4, 7) is True


def test_a_9x9_grid_holds_no_letters():
    class Session:
        def run(self, names, inputs):
            logits = np.zeros((len(inputs["input"]), 17), np.float32)
            logits[:, 8], logits[:, 11] = 2, 3  # a B more likely than an 8
            return [logits]

    reader = DigitCnn.__new__(DigitCnn)
    reader._session, reader._input_name, reader._class_values, reader._model_version = Session(), "input", list(range(17)), "test"
    for size, value in ((9, 8), (16, 11)):
        grid, _ = reader.read(np.zeros((size * size, 48, 48, 3), np.uint8))
        assert grid == [[value] * size] * size
