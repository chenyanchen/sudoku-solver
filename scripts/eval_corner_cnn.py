"""Evaluate a Corner CNN model against reviewed corners.

Per image: the largest corner error in cells, whether the size and the way up
are right, and whether the OCR reads every given from these corners.

Usage:
    uv run python scripts/eval_corner_cnn.py --model <candidate.onnx>
    uv run python scripts/eval_corner_cnn.py --labels data/labels/sudoku_labels.json \
        --corners data/labels/sudoku_corners.csv   # training images (optimistic)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.cell_extractor import CELL_PX
from backend.cv.corner_cnn_detector import DEFAULT_CORNER_CNN_MODEL, CornerCnnDetector, image_order
from backend.cv.detector import warp_grid
from backend.ocr.cnn_digit_reader import DEFAULT_CNN_MODEL, CnnDigitReader
from backend.ocr.pipeline import recognize
from scripts._paths import load_corner_labels, resolve_image_path

TESTSET = REPO_ROOT / "data" / "testset"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Corner CNN model against reviewed corners")
    parser.add_argument("--model", type=Path, default=DEFAULT_CORNER_CNN_MODEL)
    parser.add_argument("--cnn-model", type=Path, default=DEFAULT_CNN_MODEL, help="OCR model")
    parser.add_argument("--labels", type=Path, default=TESTSET / "labels.json")
    parser.add_argument("--corners", type=Path, default=TESTSET / "corners.csv")
    args = parser.parse_args()

    detector = CornerCnnDetector(model_path=str(args.model))
    if not detector.is_ready:
        raise SystemExit(detector.load_error)
    reader = CnnDigitReader(model_path=args.cnn_model)
    truth_corners = load_corner_labels(args.corners)

    rows = []
    for name, truth in json.loads(args.labels.read_text()).items():
        try:
            path = resolve_image_path(name, args.labels)
        except FileNotFoundError:
            continue  # gitignored local/ image on another machine
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        labeled = truth_corners[path.name] * np.float32([w, h])
        view = detector.find(image)
        row = {"image": name, "err": None, "size": False, "upright": False, "exact": False}
        if view is not None:
            shown, turns = image_order(labeled)
            cell = np.linalg.norm(labeled[1] - labeled[0]) / len(truth)
            found, found_turns = image_order(view.corners)
            row["err"] = float(np.linalg.norm(found - shown, axis=1).max() / cell)
            row["size"] = view.size == len(truth)
            row["upright"] = found_turns == turns
            if row["size"] and len(truth) == 9:
                row["exact"] = recognize(reader, warp_grid(image, view.corners, CELL_PX * 9)).grid == truth
        rows.append(row)
        if row["err"] is None or row["err"] > 0.15 or not (row["size"] and row["upright"] and row["exact"]):
            print({**row, "err": row["err"] and round(row["err"], 2)})

    errs = [r["err"] for r in rows if r["err"] is not None]
    print(
        f"images {len(rows)}  corner error in cells: median {np.median(errs):.3f}, p90 {np.percentile(errs, 90):.3f},"
        f" max {max(errs):.2f}  size {sum(r['size'] for r in rows)}  upright {sum(r['upright'] for r in rows)}"
        f"  exact {sum(r['exact'] for r in rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
