"""The web reading path: the Grid CNN says where, which way up and how large; the Digit CNN reads that."""

import numpy as np
import pytest

from backend.api import routes
from backend.cv.grid_cnn import GridView
from backend.cv.digits import DigitReading
from backend.solver.backtracking import CLASSIC, UNSOLVABLE, Cage

QUAD = np.float32([[10, 10], [90, 10], [90, 90], [10, 90]])
IMAGE = np.full((100, 100, 3), 255, np.uint8)


@pytest.fixture
def seen(monkeypatch):
    """Configure what the Grid CNN sees; returns the (warp side, size) of each Digit CNN call."""
    calls = []

    def configure(view):
        class GridCnn:
            def find(self, image):
                return view

        monkeypatch.setattr(routes, "_get_grid_cnn", lambda: GridCnn())
        monkeypatch.setattr(routes, "_get_digit_cnn", lambda: None)

        def read_digits(reader, warped, size):
            calls.append((warped.shape[0], size))
            # Two equal digits in a row: no solution. The reading stands as it is.
            return DigitReading([[5, 5] + [0] * (size - 2)] + [[0] * size for _ in range(size - 1)], {})

        monkeypatch.setattr(routes, "read_digits", read_digits)
        return calls

    return configure


@pytest.mark.parametrize("size", [6, 9, 16])
def test_a_grid_is_read_once_at_the_size_seen(seen, size):
    calls = seen(GridView(QUAD, size, 0.9, 0.9))
    reading = routes.read_image(IMAGE)
    assert calls == [(50 * size, size)]
    assert reading.digits.grid[0][:2] == [5, 5]  # unsolvable, and not the recognizer's business


@pytest.mark.parametrize("size", [6, 9])
def test_rules_come_from_the_lines_seen_and_decide_what_solves(seen, monkeypatch, size):
    lines, sums = np.zeros((4, size, size), bool), np.zeros((size, size), int)
    lines[[0, 2], :, -1] = lines[[1, 3], -1] = True

    class CageCnn:
        def read(self, image, corners, size_):
            assert size_ == size
            return lines, sums

    monkeypatch.setattr(routes, "_get_cage_cnn", lambda: CageCnn())
    seen(GridView(QUAD, size, 0.9, 0.9))
    assert routes.read_image(IMAGE).rules == CLASSIC
    lines[0, 0, 1] = lines[1, 0, :2] = True
    sums[0, 0] = 5
    (cage,) = routes.read_image(IMAGE).rules.cages
    assert cage == Cage(((0, 0), (0, 1)), 5)
    sums[0, 1] = 3  # two sums in one cage
    reading = routes.read_image(IMAGE)
    assert reading.rules is None and reading.status == UNSOLVABLE
    assert reading.digits.grid[0][:2] == [5, 5]  # the givens stand


@pytest.mark.parametrize("view", [None, GridView(QUAD, 0, 0.9, 0.9)])
def test_nothing_is_read_where_no_grid_is_seen(seen, view):
    calls = seen(view)
    assert routes.read_image(IMAGE) is None
    assert calls == []


def test_large_images_are_read_at_max_read_side():
    photo = np.zeros((3000, 4000, 3), np.uint8)
    assert routes.fit_for_reading(photo).shape == (1920, routes.MAX_READ_SIDE, 3)
    assert routes.fit_for_reading(IMAGE) is IMAGE
