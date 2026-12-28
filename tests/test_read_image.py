"""The web reading path: the Corner CNN says where, which way up and how large; the OCR reads that."""

import numpy as np
import pytest

from backend.api import routes
from backend.cv.corner_cnn_detector import GridView
from backend.ocr.pipeline import Recognition

QUAD = np.float32([[10, 10], [90, 10], [90, 90], [10, 90]])
IMAGE = np.full((100, 100, 3), 255, np.uint8)


@pytest.fixture
def seen(monkeypatch):
    """Configure what the Corner CNN sees; returns the (reader, warp side, size) of each OCR call."""
    calls = []

    def configure(view):
        class CornerCnn:
            def find(self, image):
                return view

        monkeypatch.setattr(routes, "_get_corner_cnn", lambda: CornerCnn())
        monkeypatch.setattr(routes, "_get_cnn_reader", lambda: "9x9 model")
        monkeypatch.setattr(routes, "_get_cnn16_reader", lambda: "16x16 model")

        def recognize(reader, warped, size):
            calls.append((reader, warped.shape[0], size))
            # Two equal digits in a row: no solution. The reading stands as it is.
            return Recognition([[5, 5] + [0] * (size - 2)] + [[0] * size for _ in range(size - 1)], {})

        monkeypatch.setattr(routes, "recognize", recognize)
        return calls

    return configure


@pytest.mark.parametrize("size, model", [(9, "9x9 model"), (16, "16x16 model")])
def test_a_grid_is_read_once_at_the_size_seen(seen, size, model):
    calls = seen(GridView(QUAD, size, 0.9, 0.9))
    reading = routes.read_image(IMAGE)
    assert calls == [(model, 50 * size, size)]
    assert reading.recognition.grid[0][:2] == [5, 5]  # unsolvable, and not the recognizer's business


@pytest.mark.parametrize("view", [None, GridView(QUAD, 0, 0.9, 0.9), GridView(QUAD, 6, 0.9, 0.9)])
def test_nothing_is_read_where_no_9x9_or_16x16_grid_is_seen(seen, view):
    calls = seen(view)
    assert routes.read_image(IMAGE) is None
    assert calls == []


def test_large_images_are_read_at_max_read_side():
    photo = np.zeros((3000, 4000, 3), np.uint8)
    assert routes.fit_for_reading(photo).shape == (1920, routes.MAX_READ_SIDE, 3)
    assert routes.fit_for_reading(IMAGE) is IMAGE
