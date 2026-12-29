"""Training must not inherit detector mistakes or split cells of one puzzle."""

import json

import cv2
import numpy as np
import pytest

from backend.cv.cell_extractor import CELL_PX, extract_cells
from backend.solver.backtracking import SudokuSolver, is_valid_grid
from scripts._paths import DEFAULT_CORNERS, load_corner_labels
from scripts.digit_augment import IGNORED, PAD, GridSample, _strokes_left, augmented, cells_of
from scripts.train_digit_cnn import REPO_ROOT, SizeBatches, build_samples, grouped_split

LABELS = json.loads((REPO_ROOT / "data" / "labels" / "sudoku_labels.json").read_text())


def test_training_uses_labeled_corners_and_keeps_puzzles_together(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(images / "board.jpg"), image)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"images/board.jpg": [[0] * 9 for _ in range(9)]}))
    corners = tmp_path / "labels.csv"
    corners.write_text(
        "image,x_tl,y_tl,x_tr,y_tr,x_br,y_br,x_bl,y_bl\n"
        "board.jpg,0,0,0.99,0,0.99,0.99,0,0.99\n"
    )
    samples = build_samples(labels, corners)
    assert len(samples) == 1 and samples[0].warp.shape == (500, 500, 3)
    assert np.all(cells_of(samples[0]) == 255) and np.all(samples[0].labels == 0)
    samples += [GridSample(samples[0].warp, np.ones((9, 9), int), "other")] * 2
    train, val = grouped_split(samples, 0.2, 42)
    assert {s.source for s in train}.isdisjoint(s.source for s in val)
    assert {len(train), len(val)} == {1, 2}  # both images of "other" on one side
    assert [s.source for s in val] == [s.source for s in grouped_split(samples, 0.2, 42)[1]]

    corners.write_text("image,x_tl,y_tl,x_tr,y_tr,x_br,y_br,x_bl,y_bl\n")
    with pytest.raises(ValueError, match="Missing ground-truth corners"):
        build_samples(labels, corners)


def _printed(size: int) -> GridSample:
    """A page with the symbol 7 in every third cell."""
    side = 50 * size + 2 * PAD
    page = np.full((side, side, 3), 255, np.uint8)
    labels = np.zeros((size, size), int)
    for i in range(0, size * size, 3):
        row, col = divmod(i, size)
        labels[row, col] = 7
        cv2.putText(page, "7", (PAD + 50 * col + 14, PAD + 50 * row + 38), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
    return GridSample(page, labels, "")


@pytest.mark.parametrize("size", [9, 16])
def test_augmented_grids_keep_their_labels_unless_covered(size):
    sample, rng = _printed(size), np.random.default_rng(1)
    np.testing.assert_array_equal(cells_of(sample), extract_cells(sample.warp[PAD:-PAD, PAD:-PAD], size))
    before, covered = sample.warp.copy(), 0
    for _ in range(60):
        cells, labels = augmented(sample, sample.warp, rng)
        assert cells.shape == (size * size, 48, 48, 3) and cells.dtype == np.uint8
        changed = labels != sample.labels.ravel()
        # Only a given can be covered: then it is blank, or too doubtful to learn from.
        assert np.all(sample.labels.ravel()[changed] == 7) and set(labels[changed]) <= {0, IGNORED}
        covered += changed.any()
    assert 0 < covered < 20
    np.testing.assert_array_equal(sample.warp, before)  # the page itself is left alone


def test_a_covered_digit_counts_by_the_strokes_in_sight():
    sample = _printed(9)
    grid = sample.warp[PAD:-PAD, PAD:-PAD]
    row, col = np.argwhere(sample.labels == 7)[0]
    at = np.s_[row * CELL_PX : (row + 1) * CELL_PX, col * CELL_PX : (col + 1) * CELL_PX]
    ink = np.argwhere(grid[at].min(2) < 100)
    covered = np.zeros(grid.shape[:2], np.uint8)
    covered[at][: ink[:, 0].min()] = 1  # up to the digit
    assert _strokes_left(grid, covered, sample.labels)[row, col] == 1
    covered[at][: ink[:, 0].max() + 1] = 1  # and all of it, though not all of the cell
    assert _strokes_left(grid, covered, sample.labels)[row, col] == 0
    assert (np.delete(_strokes_left(grid, covered, sample.labels), row * 9 + col) == 1).all()


def test_a_batch_holds_grids_of_one_size():
    samples = [_printed(9)] * 10 + [_printed(16)] * 5
    batches = SizeBatches(samples, 2, 648, shuffle=True)
    drawn = list(batches)
    assert len(drawn) == len(batches) == 3 + 3  # 20 grids by 8, and as many cells in 16x16 ones: 6 by 2
    indices = [i for batch in drawn for i in batch]
    assert len(set(indices)) == len(indices) == 26
    assert sum(samples[i % 15].labels.size == 81 for i in indices) == 20  # every copy of the size with the fewest
    assert all(len({samples[i % 15].labels.size for i in batch}) == 1 for batch in drawn)
    assert drawn != list(batches)


@pytest.mark.parametrize("arch", ["grid_gray_4-p-8", "grid_bgr_4-p-8"])
def test_a_cell_is_read_beside_the_rest_of_its_grid(arch):
    torch = pytest.importorskip("torch")
    from backend.cv.digit_cnn_arch import create_model

    model = create_model(arch, 10).eval()
    first, second = torch.randint(0, 256, (2, 81, 48, 48, 3), dtype=torch.uint8)
    with torch.no_grad():
        together = model.read_grids(torch.cat([first, second]), 2)
        torch.testing.assert_close(together[:81], model(first))  # grids do not see each other
        torch.testing.assert_close(together[81:], model(second))
        elsewhere = torch.cat([first[:1], second[1:]])
        assert not torch.allclose(model(elsewhere)[0], model(first)[0])  # the same cell in another grid


def test_labels_are_solvable_puzzles_with_reviewed_corners():
    corners = load_corner_labels(DEFAULT_CORNERS)
    for name, grid in LABELS.items():
        assert is_valid_grid(grid), name
        # 0 solutions means a transcription error; >1 is allowed (an ambiguous puzzle).
        assert SudokuSolver().count_solutions(grid) >= 1, name
        assert name.rsplit("/", 1)[-1] in corners, name


def test_corner_labels_may_lie_past_a_cropped_edge(tmp_path):
    header = "image,x_tl,y_tl,x_tr,y_tr,x_br,y_br,x_bl,y_bl\n"
    corners = tmp_path / "corners.csv"
    corners.write_text(header + "crop.png,0.07,0.12,0.70,0.12,0.70,1.03,0.07,1.03\n")
    assert load_corner_labels(corners)["crop.png"][2, 1] == pytest.approx(1.03)
    corners.write_text(header + "pixels.png,31,38,314,38,314,327,30,327\n")  # not normalized
    with pytest.raises(ValueError):
        load_corner_labels(corners)
