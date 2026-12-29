"""Compare readings with the labels: a reading is exact when its givens are the ones in the image,
and its rules a classic Sudoku's, as those of all these images are (variants: scripts/eval_cage_cnn.py).

The solver has no say here. It cannot tell a misread from a player's mistake,
and what it repaired would hide what the recognizer got wrong.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import DEFAULT_CORNERS, GATE_LABELS, load_corner_labels, resolve_image_path

from backend.api.routes import read_image
from backend.solver.backtracking import CLASSIC, Rules
from backend.cv.digits import read_digits
from backend.cv.digit_cnn import DigitCnn, DEFAULT_DIGIT_CNN_MODEL
from backend.cv.cell_extractor import CELL_PX
from backend.cv.detector import warp_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the recognizer's readings with the labels")
    parser.add_argument(
        "--labels",
        nargs="+",
        type=Path,
        default=GATE_LABELS,
        help="JSON paths: image -> grid",
    )
    parser.add_argument(
        "--digit-cnn",
        type=Path,
        default=DEFAULT_DIGIT_CNN_MODEL,
        help="ONNX model path",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output JSON path for aggregate metrics",
    )
    parser.add_argument("--detector", choices=["auto", "gt"], default="auto",
                        help="auto: the web path; gt: the labeled corners, so that only the Digit CNN is measured")
    parser.add_argument("--image-pattern", nargs="+", default=["*"], help="Filename globs, e.g. 'IMG_86*.jpg' 'IMG_870[0-8].jpg'")
    parser.add_argument("--corners", type=Path, default=DEFAULT_CORNERS)
    parser.add_argument("--strict", action="store_true", help="Exit nonzero unless every label's image was found and read exactly")
    return parser.parse_args()


def load_warped_grid(image_path: Path, corners, size: int) -> tuple[np.ndarray, Rules | None]:
    """The grid by its labeled corners, or as the web path finds it, with the rules that one sees."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    if corners is not None:
        h, w = image.shape[:2]
        return warp_grid(image, corners * np.array([w, h]), CELL_PX * size), CLASSIC
    reading = read_image(image)
    if reading is None:
        raise ValueError(f"No Sudoku grid found: {image_path}")
    return reading.warped, reading.rules


def evaluate_single_grid(pred, truth):
    total = 0
    matched = 0
    digit9_total = 0
    digit9_hit = 0
    fp_blank = 0
    size = len(truth)
    if len(pred) != size:  # read as a grid of the other size
        pred = [[0] * size for _ in range(size)]

    for r in range(size):
        for c in range(size):
            t = int(truth[r][c])
            p = int(pred[r][c])
            if t != 0:
                total += 1
                if p == t:
                    matched += 1
                if t == 9:
                    digit9_total += 1
                    if p == 9:
                        digit9_hit += 1
            else:
                if p != 0:
                    fp_blank += 1

    return {
        "grid_exact": pred == truth,
        "wrong": [[r + 1, c + 1, truth[r][c], pred[r][c]]  # row, column, printed, read
                  for r in range(size) for c in range(size) if pred[r][c] != truth[r][c]],
        "givens_total": total,
        "givens_hit": matched,
        "givens_recall": (matched / total) if total else 0.0,
        "digit9_total": digit9_total,
        "digit9_hit": digit9_hit,
        "digit9_recall": (digit9_hit / digit9_total) if digit9_total else 0.0,
        "false_positive_blank": fp_blank,
    }


def merge_metrics(all_metrics):
    agg: dict[str, int | float] = {
        "givens_total": 0,
        "givens_hit": 0,
        "digit9_total": 0,
        "digit9_hit": 0,
        "false_positive_blank": 0,
        "grid_exact": 0,
        "variant_seen": 0,
    }

    for m in all_metrics:
        for k in agg:
            agg[k] += m.get(k, 0)

    agg["givens_recall"] = (
        agg["givens_hit"] / agg["givens_total"] if agg["givens_total"] else 0.0
    )
    agg["digit9_recall"] = (
        agg["digit9_hit"] / agg["digit9_total"] if agg["digit9_total"] else 0.0
    )
    agg["images"] = len(all_metrics)
    agg["grid_exact_rate"] = agg["grid_exact"] / len(all_metrics) if all_metrics else 0.0
    return agg


def main() -> int:
    args = parse_args()

    digit_cnn = DigitCnn(model_path=args.digit_cnn)

    labels = {
        name: (grid, path) for path in args.labels for name, grid in json.loads(path.read_text(encoding="utf-8")).items()
        if any(fnmatch.fnmatch(name, pattern) for pattern in args.image_pattern)
    }
    if not labels:
        raise ValueError("No labeled images match --image-pattern")
    corners_by_name = {}
    if args.detector == "gt":
        corners_by_name = load_corner_labels(args.corners)
    metrics = []
    per_image = {}

    skipped = []
    for image_name, (truth, labels_path) in labels.items():
        try:
            image_path = resolve_image_path(image_name, labels_path)
        except FileNotFoundError:
            skipped.append(image_name)  # e.g. gitignored data/testset/local/ on another machine
            continue
        try:
            corners = corners_by_name[image_path.name] if args.detector == "gt" else None
            warped, rules = load_warped_grid(image_path, corners, len(truth))
            grid = read_digits(digit_cnn, warped, warped.shape[0] // CELL_PX).grid
            m = evaluate_single_grid(grid, truth)
            m["predicted"] = grid
            m["variant_seen"] = rules != CLASSIC
            m["grid_exact"] &= not m["variant_seen"]
        except (ValueError, FileNotFoundError, KeyError) as exc:
            m = evaluate_single_grid([[0] * len(truth) for _ in truth], truth)
            m["error"] = str(exc)
        metrics.append(m)
        per_image[image_name] = m
        if not m["grid_exact"]:
            print(f"[{args.detector}] {image_name}: {m.get('error') or m['wrong'] or 'read as a variant'}")

    if skipped:
        print(f"\nSkipped {len(skipped)} labels whose image is missing: {skipped}")
    print("\n=== Aggregate ===")
    aggregate = merge_metrics(metrics)
    print(aggregate)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as f:
            json.dump({"model": str(args.digit_cnn.resolve()), "detector": args.detector, "aggregate": aggregate, "per_image": per_image}, f, ensure_ascii=False, indent=2)
        print(f"Saved metrics JSON: {args.output_json}")

    # A missing image is not a pass: the release gate must cover every label.
    return int(args.strict and (bool(skipped) or aggregate["grid_exact"] != len(metrics)))


if __name__ == "__main__":
    raise SystemExit(main())
