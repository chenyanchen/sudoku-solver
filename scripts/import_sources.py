"""Labeled Sudoku images from public datasets -> data/sources/<source>.json and data/assets/sources_v1/<source>/.

    uv run --extra data python scripts/import_sources.py --lexski <dir> --wicht <dir>

What each source is for was settled before any model read it (data/sources/README.md).
A puzzle stays on one side: lexski-train leaves out those that lexski-val, lexski-test or
our test set show too, and val and test leave out those that our training images show.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import SOURCES, SOURCE_IMAGES  # noqa: E402

SAME = 17, 0.9  # cells filled in alike in two grids, and their share of those filled in in both, that make them one puzzle

# Of the 59 labels without a solution 51 are what the image shows: a player's mistakes. Checked 2026-12-30, blind, against
# a second transcription.
FIXED = {  # image: {(row, column): digit}
    "govl8x6gjhec1.webp": {(6, 3): 0},  # scribbled out among small notes
    "hwyfvelratpc1.webp": {(0, 4): 8},
    "sc8axhwz77oc1.webp": {(2, 4): 0},  # an arrow over a blank
}
UNCLEAR = {"10d54isq5tic1.webp", "lg83k7anamlc1.webp", "oja03pc2ayoc1.webp", "pjaci3sogipc1.webp"}  # erased digits, or others laid over them


def lexski(root: Path, split: str) -> dict[Path, tuple[np.ndarray, np.ndarray]]:
    """image -> (givens, corners in pixels). Their corners: top left, bottom left, bottom right, top right."""
    labels = {}
    for line in (root / "data" / split / "metadata.jsonl").read_text().splitlines():
        entry = json.loads(line)
        path = root / "data" / split / entry["file_name"].replace("\\", "/")
        if path.name in UNCLEAR:
            continue
        cells = np.array(entry["cells"])  # whether the cell is filled in, then a flag per digit
        givens = np.where(cells[:, :, 0] == 1, cells[:, :, 1:].argmax(2) + 1, 0)
        for cell, digit in FIXED.get(path.name, {}).items():
            givens[cell] = digit
        corners = np.float64(entry["keypoints"]).reshape(4, 2)[[0, 3, 2, 1]]
        labels[path] = givens, corners
    return labels


def wicht(root: Path) -> dict[Path, tuple[np.ndarray, None]]:
    """image -> (givens, None). Next to each image: the phone, the image's format, nine rows of digits."""
    rows = lambda path: [line.split() for line in path.read_text().splitlines()[2:] if line.strip()]
    return {path.with_suffix(".jpg"): (np.array(rows(path), int), None) for path in sorted(root.rglob("*.dat"))}


def same_puzzle(a: np.ndarray, others: np.ndarray) -> bool:
    if not len(others):
        return False
    both = (others > 0) & (a > 0)
    alike = (both & (others == a)).sum((1, 2))
    return bool(((alike >= SAME[0]) & (alike >= SAME[1] * both.sum((1, 2)))).any())


def our_grids(path: Path) -> np.ndarray:
    return np.array([grid for grid in json.loads(path.read_text()).values() if len(grid) == 9])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lexski", type=Path, required=True, help="huggingface.co/datasets/Lexski/sudoku-image-recognition")
    parser.add_argument("--wicht", type=Path, required=True, help="v2_train and v2_test of github.com/wichtounet/sudoku_dataset")
    args = parser.parse_args()

    trained, tested = our_grids(REPO_ROOT / "data/labels/sudoku_labels.json"), our_grids(REPO_ROOT / "data/testset/labels.json")
    found = {"wicht": wicht(args.wicht), **{f"lexski-{split}": lexski(args.lexski, split) for split in ("val", "test", "train")}}
    grids = {name: np.array([givens for givens, _ in labels.values()]) for name, labels in found.items()}
    elsewhere = {
        "wicht": trained, "lexski-val": trained, "lexski-test": np.concatenate([trained, grids["lexski-val"]]),
        "lexski-train": np.concatenate([tested, grids["wicht"], grids["lexski-val"], grids["lexski-test"]]),
    }
    for name, labels in found.items():
        shutil.rmtree(SOURCE_IMAGES / name, ignore_errors=True)
        (SOURCE_IMAGES / name).mkdir(parents=True)
        kept = {}
        for path, (givens, corners) in labels.items():
            if not givens.any() or same_puzzle(givens, elsewhere[name]):
                continue
            image_name = f"{path.parent.name}-{path.name}" if name == "wicht" else path.name
            shutil.copyfile(path, SOURCE_IMAGES / name / image_name)
            kept[image_name] = {"givens": ["".join(map(str, row)) for row in givens.tolist()]}
            if corners is not None:
                height, width = cv2.imread(str(path)).shape[:2]
                kept[image_name]["corners"] = (corners / [width, height]).round(5).tolist()
        SOURCES.mkdir(exist_ok=True)
        lines = ",\n".join(f"{json.dumps(image)}: {json.dumps(label, separators=(',', ':'))}" for image, label in sorted(kept.items()))
        (SOURCES / f"{name}.json").write_text(f"{{\n{lines}\n}}\n")
        print(f"{name}: {len(kept)} of {len(labels)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
