"""The Cage CNN's labels: what is drawn, what is learned and what is scored must agree."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.cv.cage_cnn import rules_shown, warp_with_margin
from backend.cv.cage_cnn_arch import MARGIN, MAX_SUM, PX
from backend.solver.backtracking import CLASSIC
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
    assert rules_shown(lines, sums) == CLASSIC


def test_the_warp_leaves_a_margin_around_the_grid():
    image = np.zeros((400, 400, 3), np.uint8)
    image[50:350, 50:350] = 255
    warped = warp_with_margin(image, np.float32([[50, 50], [350, 50], [350, 350], [50, 350]]), 6)
    assert warped.shape == (6 * PX + 2 * MARGIN,) * 2 + (3,)
    middle = warped[len(warped) // 2, :, 0]
    assert middle[: MARGIN - 2].max() == 0 and middle[MARGIN + 2 : -MARGIN - 2].min() == 255 and middle[-MARGIN + 2 :].max() == 0


def test_a_large_image_is_averaged_not_picked_from():
    image = np.zeros((1000, 1000, 3), np.uint8)
    image[::3] = image[1::3] = 255  # finer than the model's pixels: a third black, wherever one looks
    warped = warp_with_margin(image, np.float32([[50, 50], [950, 50], [950, 950], [50, 950]]), 6)
    inside = warped[2 * MARGIN : -2 * MARGIN, 2 * MARGIN : -2 * MARGIN].astype(int)
    assert abs(inside - 170).max() < 60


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


def test_a_grid_without_lines_for_regions_has_the_usual_boxes():
    lines, sums = truth(None, 9)
    lines[2, :, :-1] = lines[3, :-1] = False
    assert rules_shown(lines, sums) == CLASSIC
    lines[2, :, 4] = True  # two halves are no regions
    assert rules_shown(lines, sums) is None


def test_a_sum_is_read_as_its_tens_and_ones():
    torch = pytest.importorskip("torch")
    from backend.cv.cage_cnn_arch import create_cage_model

    model = create_cage_model()
    pairs = list(zip(model.tens.tolist(), model.ones.tolist()))
    assert len(set(pairs)) == MAX_SUM + 1, "no two sums look the same"
    assert pairs[7][0] == pairs[0][0] and pairs[17][1] == pairs[7][1] == pairs[37][1]
    for n in (6, 9):
        side = PX * n + 2 * MARGIN
        borders, sums = model.eval()(torch.zeros(1, side, side, 3, dtype=torch.uint8))
        assert borders.shape == (1, 4, n, n) and sums.shape == (1, MAX_SUM + 1, n, n)


@pytest.mark.parametrize("name", LABELS)
def test_lines_and_sums_make_the_cages_and_regions_they_were_drawn_from(name):
    label = LABELS[name]
    rules = rules_shown(*truth(label, 9))
    assert {(tuple(9 * r + c for r, c in cage.cells), cage.sum) for cage in rules.cages} == {
        (tuple(sorted(cage["cells"])), cage["sum"]) for cage in label.get("cages", [])}
    if "regions" not in label:
        assert rules.regions is None
    else:  # the same areas, whatever their numbers
        pairs = {(a, b) for ours, theirs in zip(rules.regions, label["regions"]) for a, b in zip(ours, theirs)}
        assert len(pairs) == 9


@pytest.mark.parametrize("size", [6, 9])
def test_a_classic_grid_shows_no_rules(size):
    assert rules_shown(*truth(None, size)) == CLASSIC


def test_lines_and_sums_that_do_not_fit_together_are_no_rules():
    label = LABELS["7511c558"]
    lines, sums = truth(label, 9)
    two = sums.copy()
    two[8, 8] = 5  # that cage has its sum in (7, 8)
    assert rules_shown(lines, two) is None
    stray = lines.copy()
    stray[0, 7, 1] = True  # a line that ends inside a cage of four
    assert rules_shown(stray, sums) is None
    jigsaw, none = truth(LABELS["3e5d4bfc"], 9)
    jigsaw[2][tuple(np.argwhere(jigsaw[2, :, :-1])[0])] = False  # two regions that run together
    assert rules_shown(jigsaw, none) is None


def test_a_few_stray_lines_and_sums_are_no_variant():
    lines, sums = truth(None, 9)
    lines[2, 0, 2] = False  # two boxes that run together
    lines[3, 4, 5:8] = True
    lines[0, 7, 1] = True  # a line that encloses nothing
    sums[3, 3] = 14  # a pencil mark, say
    assert rules_shown(lines, sums) == CLASSIC


def test_one_cage_left_is_still_a_cage():
    lines, sums = truth({"cages": [{"cells": [0, 1, 9, 10], "sum": 10}]}, 9)
    assert [cage.sum for cage in rules_shown(lines, sums).cages] == [10]
    lines[0, 0, 0] = True  # a line that ends inside it: unclear, but no classic grid
    assert rules_shown(lines, sums) is None
