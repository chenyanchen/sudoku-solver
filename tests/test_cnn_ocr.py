"""Tests for CNN OCR reader behavior."""

from pathlib import Path

import pytest

from backend.ocr.cnn_digit_reader import CnnDigitReader
from backend.solver.backtracking import is_valid_placement


def test_cnn_reader_raises_for_missing_model(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        CnnDigitReader(model_path=tmp_path / "missing.onnx")


def test_is_valid_placement_checks_row_col_box():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = 7
    grid[1][1] = 7

    assert is_valid_placement(grid, 0, 2, 7) is False  # row conflict
    assert is_valid_placement(grid, 2, 0, 7) is False  # col conflict
    assert is_valid_placement(grid, 2, 2, 7) is False  # box conflict
    assert is_valid_placement(grid, 4, 4, 7) is True
