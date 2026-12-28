from __future__ import annotations

import random

import numpy as np
import pytest

from backend.cv.corner_cnn import PAD_COLOR, CornerCnn, crop_around, image_order, reading_order


class Session:
    """Answers each pass with the next (corners, turns, size)."""

    def __init__(self, *passes):
        self.passes = iter(passes)

    def run(self, names, inputs):
        assert names == ["corners", "turns", "size"]
        return [np.float32([output]) for output in next(self.passes)]


def _detector(*passes):
    detector = CornerCnn.__new__(CornerCnn)
    detector._input_name, detector._input_size = "input", 256
    detector._session = Session(*passes)
    return detector


WHOLE = [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]
IN_CROP = [1 / 6, 1 / 6, 5 / 6, 1 / 6, 5 / 6, 5 / 6, 1 / 6, 5 / 6]  # the same quad, in the crop around it
UPRIGHT, NINE = [1, 0, 0, 0], [0, 0, 1, 0]


def test_both_views_vote_and_the_crop_places_the_corners():
    # The digits are too small in the whole image to say which way up they are.
    view = _detector(
        (WHOLE, [0.4, 0.3, 0.2, 0.1], [0.5, 0, 0.45, 0.05]),
        (IN_CROP, [0.05, 0.9, 0.03, 0.02], [0.1, 0, 0.85, 0.05]),
    ).find(np.zeros((400, 400, 3), np.uint8))

    assert view.size == 9 and view.size_prob == pytest.approx(0.65)
    # Turned a quarter clockwise: the reader's top left is the image's top right.
    np.testing.assert_allclose(view.corners, [[300, 100], [300, 300], [100, 300], [100, 100]], atol=2)


def test_an_image_without_a_grid_is_not_a_detection():
    blank = np.full((450, 450, 3), 255, dtype=np.uint8)
    nothing = (WHOLE, UPRIGHT, [0.9, 0, 0.1, 0]), (IN_CROP, UPRIGHT, [0.8, 0, 0.2, 0])
    assert _detector(*nothing).detect(blank) is None
    assert _detector((WHOLE, UPRIGHT, NINE), (IN_CROP, UPRIGHT, NINE)).detect(blank) is not None
    crossed = [0.25, 0.25, 0.75, 0.75, 0.75, 0.25, 0.25, 0.75]
    assert _detector((crossed, UPRIGHT, NINE)).find(blank) is None


def test_geometric_confidence_prefers_valid_perspective_quad():
    corners = np.array(
        [[80.0, 120.0], [880.0, 90.0], [930.0, 840.0], [110.0, 890.0]],
        dtype=np.float32,
    )

    score = CornerCnn._geometric_confidence(corners, corners, 1000, 1000)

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

    score = CornerCnn._geometric_confidence(corners_raw, corners_clipped, 1000, 1000)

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


@pytest.mark.parametrize("turns", range(4))
def test_turned_grids_are_read_from_their_top_left(turns):
    pytest.importorskip("mlflow")
    from scripts.train_corner_cnn import quarter_turns

    image = np.zeros((200, 200, 3), dtype=np.uint8)
    corners = np.float32([[40, 30], [150, 40], [160, 170], [30, 160]])  # as read
    for i, (x, y) in enumerate(corners.astype(int)):
        image[y, x] = 50 * (i + 1)
    turned, points = quarter_turns(image, corners, turns)

    for i, (x, y) in enumerate(points.astype(int)):
        assert (turned[y, x] == 50 * (i + 1)).all()
    shown, seen_turns = image_order(points)
    assert seen_turns == turns
    assert shown[0].sum() < 110 and shown[2].sum() > 290  # top left and bottom right of the image
    assert (reading_order(shown, seen_turns) == points).all()


@pytest.mark.parametrize("turns", range(4))
def test_the_turns_follow_from_where_the_positions_are(turns):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mlflow")
    from backend.cv.corner_cnn_arch import turns_from_places
    from scripts.train_corner_cnn import places_in

    shown = torch.tensor([[[0.2, 0.15], [0.75, 0.2], [0.8, 0.85], [0.15, 0.8]]])  # as the image shows them
    reader = shown.roll(-turns, 1)
    ys, xs = torch.meshgrid((torch.arange(48) + 0.5) / 48, (torch.arange(48) + 0.5) / 48, indexing="ij")
    u, v = places_in(reader, xs, ys)
    inside = ((u > 0) & (u < 1) & (v > 0) & (v < 1)).float()
    assert 0.3 < inside.mean() < 0.5

    # Each corner of the grid is a corner of the square, in reading order.
    x, y = reader[0].T
    at = torch.stack(places_in(reader, x[None], y[None]))[:, 0, 0]
    torch.testing.assert_close(at, torch.tensor([[0.0, 1, 1, 0], [0, 0, 1, 1]]), atol=1e-4, rtol=0)

    logits = turns_from_places(inside, torch.stack([u, v], 1), shown)
    assert logits.softmax(1)[0, turns] > 0.99


def test_beside_the_grid_there_is_no_grid():
    pytest.importorskip("mlflow")
    from scripts.train_corner_cnn import beside_grid

    image = np.zeros((400, 200, 3), dtype=np.uint8)
    image[100:290, 5:195] = 255
    corners = np.float32([[5, 100], [195, 100], [195, 290], [5, 290]]) / [200, 400]
    for seed in range(10):
        strip = beside_grid(image, corners, random.Random(seed))
        assert strip.shape[1] == 200 and not strip.any()
    assert beside_grid(image[100:290], np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), random.Random(0)) is None


def test_a_window_covers_one_corner():
    pytest.importorskip("mlflow")
    from scripts.train_corner_cnn import cover_corner

    corners = np.float32([[50, 50], [230, 50], [230, 230], [50, 230]])
    for seed in range(20):
        random.seed(seed)
        np.random.seed(seed)
        changed = (cover_corner(np.full((288, 288, 3), 7, np.uint8), corners) != 7).any(axis=2)
        assert changed.any()
        assert not changed[105:175, 105:175].any()  # at most 2.5 of the 9 cells in
