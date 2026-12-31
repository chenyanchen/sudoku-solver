"""The labels from public datasets must stay well-formed, and those that measure must stay out of training."""

import json

import numpy as np
import pytest

from scripts._paths import REPO_ROOT, SOURCES, TRAIN_SOURCES
from scripts.eval_sources import chance, changed, interval
from scripts.import_sources import our_grids, same_puzzle

LABELS = {path.stem: json.loads(path.read_text()) for path in SOURCES.glob("*.json")}
GRIDS = {name: np.array([[[int(v) for v in row] for row in label["givens"]] for label in labels.values()])
         for name, labels in LABELS.items()}


def test_labels_are_grids_with_corners_near_the_image():
    assert set(LABELS) == {"wicht", "lexski-train", "lexski-val", "lexski-test"}
    for name, grids in GRIDS.items():
        assert grids.shape[1:] == (9, 9) and grids.min() >= 0 and grids.max() <= 9 and grids.any(axis=(1, 2)).all(), name
        for label in LABELS[name].values():
            corners = np.array(label.get("corners", [[0, 0], [1, 0], [1, 1], [0, 1]]))
            assert corners.shape == (4, 2) and (np.abs(corners - 0.5) < 0.7).all()


@pytest.mark.parametrize("measure", ["wicht", "lexski-val", "lexski-test"])
def test_no_puzzle_is_both_trained_on_and_measured(measure):
    assert measure not in TRAIN_SOURCES
    trained = np.concatenate([*(GRIDS[source] for source in TRAIN_SOURCES), our_grids(REPO_ROOT / "data/labels/sudoku_labels.json")])
    assert not [i for i, grid in enumerate(GRIDS[measure]) if same_puzzle(grid, trained)]


def test_a_changed_copy_shows_the_whole_image():
    image = np.zeros((300, 200, 3), np.uint8)
    image[5:25, 5:25] = image[5:25, -25:-5] = image[-25:-5, 5:25] = image[-25:-5, -25:-5] = 255
    for seed in range(20):
        copy = changed(image, np.random.default_rng(seed)).max(axis=2) > 128
        h, w = copy.shape
        assert all(part.any() for part in (copy[:h // 2, :w // 2], copy[:h // 2, w // 2:], copy[h // 2:, :w // 2], copy[h // 2:, w // 2:]))
        assert not (copy[0].any() or copy[-1].any() or copy[:, 0].any() or copy[:, -1].any())


def test_interval_and_chance():
    low, high = interval(125, 128)
    assert 0.93 < low < 0.94 and 0.99 < high < 0.995
    assert chance(5, 5) == 1 and chance(0, 0) == 1 and chance(0, 6) == pytest.approx(2 / 64) and chance(9, 1) == chance(1, 9)
