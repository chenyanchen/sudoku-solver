"""Regression tests: exact readings of sample screenshots."""

from pathlib import Path

import os

import cv2
import numpy as np
import pytest

from backend.api.routes import read_image
from backend.cv.digits import read_digits
from backend.cv.grid_detector import has_regular_grid_lines
from backend.cv.digit_cnn import DigitCnn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "images"

EXPECTED_SAMPLE_GRIDS = {
    "sudoku_2.jpg": [
        [6, 0, 8, 0, 0, 3, 0, 2, 4],
        [4, 3, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 5, 0, 0, 8, 0],
        [8, 6, 0, 4, 7, 0, 0, 3, 0],
        [0, 7, 4, 1, 6, 2, 8, 9, 5],
        [1, 0, 0, 5, 0, 0, 0, 0, 7],
        [2, 0, 6, 0, 4, 0, 1, 0, 0],
        [0, 4, 3, 8, 0, 0, 6, 0, 0],
        [0, 8, 0, 7, 2, 6, 9, 0, 0],
    ],
    "sudoku_3.jpg": [
        [3, 0, 2, 1, 0, 6, 9, 0, 0],
        [0, 8, 0, 0, 0, 0, 0, 0, 2],
        [0, 7, 0, 0, 3, 0, 0, 0, 0],
        [0, 0, 8, 0, 0, 0, 0, 0, 0],
        [2, 0, 6, 0, 1, 0, 0, 0, 4],
        [0, 0, 0, 4, 0, 0, 7, 0, 0],
        [1, 0, 4, 0, 6, 0, 0, 0, 7],
        [0, 0, 0, 0, 0, 9, 0, 5, 0],
        [0, 3, 0, 0, 0, 0, 0, 0, 0],
    ],
}


def _recognize_sample_grid(reader: DigitCnn, image_name: str) -> list[list[int]]:
    image_path = DATA_IMAGE_ROOT / image_name
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read sample image: {image_path}")

    reading = read_image(image)
    if reading is None:
        raise ValueError(f"Failed to detect Sudoku grid from: {image_path}")

    return read_digits(reader, reading.warped).grid


@pytest.fixture(scope="module")
def sample_grids() -> dict[str, list[list[int]]]:
    model_path = os.getenv("DIGIT_CNN_MODEL_PATH")
    if model_path is None:
        pytest.skip("DIGIT_CNN_MODEL_PATH not set")
    if not Path(model_path).exists():
        pytest.skip(f"CNN model file is missing: {model_path}")

    reader = DigitCnn(model_path=model_path)

    return {
        image_name: _recognize_sample_grid(reader, image_name)
        for image_name in EXPECTED_SAMPLE_GRIDS
    }


def test_recognize_9_in_sudoku_2(sample_grids):
    grid = sample_grids["sudoku_2.jpg"]
    assert grid[4][7] == 9  # r5c8
    assert grid[8][6] == 9  # r9c7


def test_recognize_9_in_sudoku_3(sample_grids):
    grid = sample_grids["sudoku_3.jpg"]
    assert grid[0][6] == 9  # r1c7
    assert grid[7][5] == 9  # r8c6


def test_blank_cells_not_false_positive_in_sudoku_3(sample_grids):
    grid = sample_grids["sudoku_3.jpg"]
    assert grid[5][7] == 0  # r6c8
    assert grid[6][7] == 0  # r7c8


@pytest.mark.parametrize(
    "image_name,minimum_recall",
    [("sudoku_2.jpg", 35), ("sudoku_3.jpg", 21)],
)
def test_given_digit_recall_floor(sample_grids, image_name, minimum_recall):
    predicted = sample_grids[image_name]
    expected = EXPECTED_SAMPLE_GRIDS[image_name]

    matched = 0
    total_givens = 0
    for row in range(9):
        for col in range(9):
            truth = expected[row][col]
            if truth == 0:
                continue
            total_givens += 1
            if predicted[row][col] == truth:
                matched += 1

    assert total_givens > 0
    assert matched >= minimum_recall


def test_sudoku_20_framed_grid_detected():
    """sudoku_20.jpg has a decorative border; the inner grid must be found."""
    image_path = DATA_IMAGE_ROOT / "sudoku_20.jpg"
    if not image_path.exists():
        pytest.skip(f"Test image not found: {image_path}")

    image = cv2.imread(str(image_path))
    assert image is not None, f"Failed to read {image_path}"

    reading = read_image(image)
    assert reading is not None, "read_image returned None for sudoku_20"

    gray = cv2.cvtColor(reading.warped, cv2.COLOR_BGR2GRAY)
    assert has_regular_grid_lines(gray), (
        "Warped grid from sudoku_20 does not have regular grid lines — "
        "likely detected the decorative border instead of the inner grid"
    )


@pytest.mark.parametrize("rotation", [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE])
@pytest.mark.parametrize("image_name", list(EXPECTED_SAMPLE_GRIDS))
def test_sideways_photo_reads_as_upright(sample_grids, image_name, rotation):
    """Phone photos are often sideways with an upright EXIF orientation."""
    image = cv2.rotate(cv2.imread(str(DATA_IMAGE_ROOT / image_name)), rotation)
    reading = read_image(image)
    assert reading is not None
    assert reading.digits.grid == EXPECTED_SAMPLE_GRIDS[image_name]


@pytest.mark.skipif(not os.getenv("DIGIT_CNN_MODEL_PATH"), reason="needs the released models")
def test_reads_a_6x6_grid():
    # The labeled images have none: every 6x6 upload so far is in the test set.
    grid = [[1, 5, 0, 0, 0, 3], [0, 3, 0, 0, 2, 0], [0, 6, 0, 0, 1, 0], [3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 1], [0, 0, 3, 2, 0, 0]]
    cell, left, top = 90, 60, 80
    page = np.full((700, 660, 3), 255, np.uint8)
    for i in range(7):
        across, down = 5 if i % 3 == 0 else 1, 5 if i % 2 == 0 else 1
        cv2.line(page, (left + i * cell, top), (left + i * cell, top + 6 * cell), (40, 40, 40), across)
        cv2.line(page, (left, top + i * cell), (left + 6 * cell, top + i * cell), (40, 40, 40), down)
    for row in range(6):
        for col in range(6):
            if grid[row][col]:
                at = (left + col * cell + 27, top + row * cell + 64)
                cv2.putText(page, str(grid[row][col]), at, cv2.FONT_HERSHEY_DUPLEX, 1.8, (30, 30, 30), 3, cv2.LINE_AA)
    assert read_image(page).digits.grid == grid
