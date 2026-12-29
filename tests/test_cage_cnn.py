"""The Cage CNN's labels: what is drawn, what is learned and what is scored must agree."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.cv.cage_cnn import warp_with_margin
from backend.cv.cage_cnn_arch import MARGIN, MAX_SUM, PX
from scripts.eval_cage_cnn import truth

VARIANTS = Path(__file__).resolve().parents[1] / "data" / "variants"
LABELS = {f"{name}{k}": v for name in ("", "dev_") for k, v in json.loads((VARIANTS / f"{name}labels.json").read_text()).items()}


@pytest.mark.parametrize("name", LABELS)
def test_variant_labels_hold_together(name):
    label = LABELS[name]
    assert [len(row) for row in label["givens"]] == [9] * 9
    cells = [i for cage in label.get("cages", []) for i in cage["cells"]]
    assert len(cells) == len(set(cells)) and set(cells) <= set(range(81))
    assert all(1 <= cage["sum"] <= MAX_SUM for cage in label.get("cages", []))
    if len(cells) == 81:
        assert sum(cage["sum"] for cage in label["cages"]) == 405
    if "regions" in label:
        assert sorted("".join(label["regions"])) == sorted("123456789" * 9)


def test_truth_of_a_classic_grid_has_boxes_and_no_cages():
    lines, sums = truth(None, 6)
    assert not sums.any()
    assert not lines[0, :, :-1].any() and not lines[1, :-1].any()
    assert lines[2].all(axis=0).tolist() == [False, False, True, False, False, True]
    assert lines[3].all(axis=1).tolist() == [False, True, False, True, False, True]


def test_the_warp_leaves_a_margin_around_the_grid():
    image = np.zeros((400, 400, 3), np.uint8)
    image[50:350, 50:350] = 255
    warped = warp_with_margin(image, np.float32([[50, 50], [350, 50], [350, 350], [50, 350]]), 6)
    assert warped.shape == (6 * PX + 2 * MARGIN,) * 2 + (3,)
    middle = warped[len(warped) // 2, :, 0]
    assert middle[: MARGIN - 2].max() == 0 and middle[MARGIN + 2 : -MARGIN - 2].min() == 255 and middle[-MARGIN + 2 :].max() == 0


def test_an_outline_goes_around_its_region():
    pytest.importorskip("PIL")
    from scripts.synth_cage_cnn_data import edges

    ids = np.full((3, 3), -1)
    ids[0, 0] = ids[1, 0] = ids[1, 1] = 0  # an L: five outer corners, one inner
    segments = {tuple(round(float(v), 3) for v in e[:4]) for e in edges(ids, 0.1)}
    ends = [p for a, b, c, d in segments for p in ((a, b), (c, d))]
    assert {(0.1, 0.1), (0.9, 0.1), (0.9, 1.1), (1.9, 1.1), (1.9, 1.9), (0.1, 1.9)} <= set(ends)
    assert all(ends.count(p) == 2 for p in set(ends)), "each line begins where another one ends"


def test_training_and_scoring_agree_on_the_lines():
    pytest.importorskip("torch")
    from scripts.train_cage_cnn import borders, boxes

    for n in (6, 9):
        learned = borders(np.full((n, n), -1), boxes(n))
        scored = truth(None, n)[0].astype(np.float32)
        scored[[0, 2], :, -1] = scored[[1, 3], -1] = 0
        assert np.array_equal(learned, scored)
