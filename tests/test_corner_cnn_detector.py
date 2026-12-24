from __future__ import annotations

import random

import numpy as np
import pytest

from backend.cv.corner_cnn_detector import PAD_COLOR, CornerCnnDetector, crop_around


def test_corners_without_a_grid_are_not_a_detection(monkeypatch):
    detector = CornerCnnDetector.__new__(CornerCnnDetector)
    detector._input_name = "image"
    detector._input_size = 256

    class Session:
        def run(self, *args):
            return [np.array([[0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]], dtype=np.float32)]

    monkeypatch.setattr(detector, "_session", Session(), raising=False)
    blank = np.full((450, 450, 3), 255, dtype=np.uint8)

    assert detector.predict(blank) is not None
    assert detector.detect(blank) is None


def test_geometric_confidence_prefers_valid_perspective_quad():
    corners = np.array(
        [[80.0, 120.0], [880.0, 90.0], [930.0, 840.0], [110.0, 890.0]],
        dtype=np.float32,
    )

    score = CornerCnnDetector._geometric_confidence(corners, corners, 1000, 1000)

    assert score > 0.8


def test_geometric_confidence_penalizes_out_of_bounds_predictions():
    corners_raw = np.array(
        [[-120.0, 150.0], [920.0, 80.0], [980.0, 860.0], [60.0, 910.0]],
        dtype=np.float32,
    )
    corners_clipped = np.array(
        [[0.0, 150.0], [920.0, 80.0], [980.0, 860.0], [60.0, 910.0]],
        dtype=np.float32,
    )

    score = CornerCnnDetector._geometric_confidence(corners_raw, corners_clipped, 1000, 1000)

    assert score < 0.7



def test_crop_around_goes_on_in_gray_past_the_image():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[20, 0] = 255
    crop, offset = crop_around(image, np.float32([[0, 10], [90, 10], [90, 99], [0, 99]]))

    assert offset.tolist() == [-22, -12]
    assert crop.shape == (134, 135, 3)
    assert (crop[20 + 12, 22] == 255).all()
    assert (crop[:, :22] == PAD_COLOR).all() and (crop[112:] == PAD_COLOR).all()


def test_close_view_keeps_the_corners_on_the_grid():
    pytest.importorskip("mlflow")
    from scripts.train_corner_cnn import close_view

    # The two bottom corners are marked; the cut may put any of them in the gray.
    image = np.zeros((400, 300, 3), dtype=np.uint8)
    corners = np.float32([[60, 80], [250, 90], [240, 330], [50, 320]])
    for i, (x, y) in enumerate(corners.astype(int)):
        image[y, x] = 50 * (i + 1)
    seen = cut = 0
    for seed in range(60):
        view, normalized = close_view(image, corners / [300, 400], random.Random(seed))
        for i, (x, y) in enumerate(np.rint(normalized * [view.shape[1], view.shape[0]]).astype(int)):
            assert 0 <= x < view.shape[1] and 0 <= y < view.shape[0]
            if (view[y, x] == PAD_COLOR).all():
                cut += 1
            else:
                assert (view[y, x] == 50 * (i + 1)).all()
                seen += 1
    assert seen > 100 and cut > 10
