"""Score a Cage CNN on real images: killers and jigsaws, and classic grids, where it should see nothing.

- dev: data/variants/dev_labels.json, screenshots from public sites; choose models by these and by the classic grids.
- uploads: data/variants/labels.json; for reporting only.
- classic: uploads in neither the training nor the test set.

Corners come from the Grid CNN, as in use. A grid is exact when its rules are the
label's. Lines and sums that do not fit together make none (`none`): such a
mistake shows, any other goes unseen.

Usage:
    uv run python scripts/eval_cage_cnn.py --model <cage_cnn.onnx> [--output-json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.cage_cnn import CageCnn, rules_shown  # noqa: E402
from backend.cv.cage_cnn_arch import BORDERS  # noqa: E402
from backend.solver.backtracking import BOXES  # noqa: E402

VARIANTS = REPO_ROOT / "data" / "variants"
UPLOADS = REPO_ROOT / "data" / "production" / "images"
DEV_IMAGES = REPO_ROOT / "data" / "assets" / "variants_dev"
# Neither killer nor jigsaw, nor classic: other variants, 16x16, and boards that are no Sudoku.
OTHER = ("074feea6", "0c0b80a6", "efd9cd65", "0ceb45fa", "ae33e6e9")


def truth(label: dict | None, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The lines (BORDERS) and sums of a label; of a classic grid without one."""
    bh, bw = BOXES[n]
    cages, sums = np.full(n * n, -1), np.zeros(n * n, int)
    regions = np.add.outer(np.arange(n) // bh * (n // bw), np.arange(n) // bw)
    for k, cage in enumerate((label or {}).get("cages", [])):
        cages[cage["cells"]] = k
        sums[min(cage["cells"])] = cage["sum"]
    if label and "regions" in label:
        regions = np.array([[int(v) for v in row] for row in label["regions"]])
    lines = np.ones((4, n, n), bool)
    for i, ids in enumerate((cages.reshape(n, n), regions)):
        lines[2 * i, :, :-1] = ids[:, :-1] != ids[:, 1:]
        lines[2 * i + 1, :-1] = ids[:-1] != ids[1:]
    return lines, sums.reshape(n, n)


def _load(model: str) -> None:
    global CAGES
    cv2.setNumThreads(1)
    CAGES = CageCnn(Path(model), threads=1)


def score(job: tuple[str, str, dict | None]) -> dict:
    from backend.api.routes import _get_grid_cnn, fit_for_reading

    kind, path, label = job
    image = fit_for_reading(cv2.imread(path))
    view = _get_grid_cnn().find(image)
    result = {"kind": kind, "image": Path(path).name[:24], "size": view.size if view else 0}
    if result["size"] not in (6, 9):
        return result | {"read": False}
    lines, sums = CAGES.read(image, view.corners, view.size)
    true_lines, true_sums = truth(label, view.size)
    off = {name: int(n) for name, n in zip(BORDERS, (lines != true_lines).sum((1, 2)))}
    rules = rules_shown(lines, sums)
    return result | {
        "read": True, "exact": rules is not None and rules == rules_shown(true_lines, true_sums), "none": rules is None,
        "cages": off["cage_right"] + off["cage_below"], "regions": off["region_right"] + off["region_below"],
        "sums": [[int(r), int(c), int(true_sums[r, c]), int(sums[r, c])] for r, c in np.argwhere(sums != true_sums)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()

    labels = {name: json.loads((VARIANTS / f"{name}labels.json").read_text()) for name in ("dev_", "")}
    find = lambda sha: str(next(UPLOADS.glob(f"{sha}*")))
    jobs = [("dev", str(DEV_IMAGES / name), label) for name, label in labels["dev_"].items()]
    jobs += [("uploads", find(sha), label) for sha, label in labels[""].items()]
    known = " ".join((REPO_ROOT / p).read_text() for p in (
        "data/labels/sudoku_labels.json", "data/labels/sudoku16_labels.json", "data/testset/labels.json"))
    jobs += [("classic", str(p), None) for p in sorted(UPLOADS.iterdir())
             if p.name[:8] not in known and p.name[:8] not in labels[""] and p.name[:8] not in OTHER]
    with ProcessPoolExecutor(args.workers, initializer=_load, initargs=(str(args.model),)) as pool:
        results = list(pool.map(score, jobs, chunksize=4))

    aggregate = {}
    for kind in ("dev", "uploads", "classic"):
        read = [r for r in results if r["kind"] == kind and r["read"]]
        aggregate[kind] = {"images": sum(r["kind"] == kind for r in results), "read": len(read),
                           "exact": sum(r["exact"] for r in read), "none": sum(r["none"] for r in read),
                           "cage_lines": sum(r["cages"] for r in read), "region_lines": sum(r["regions"] for r in read),
                           "sums": sum(len(r["sums"]) for r in read)}
        for r in read:
            if kind != "classic" or not r["exact"]:
                verdict = "exact" if r["exact"] else "none" if r["none"] else "WRONG"
                print(f"{kind:8} {r['image']:26} {verdict:5} wrong cage lines {r['cages']:3}, region lines {r['regions']:3},"
                      f" sums [row, column, true, read] {r['sums'][:6]}{' ...' if len(r['sums']) > 6 else ''}")
    print(json.dumps(aggregate, indent=1))
    if args.output_json:
        summary = " ".join(f"{k} {v['exact']}/{v['read']}" for k, v in aggregate.items())
        args.output_json.write_text(json.dumps({"summary": summary, "aggregate": aggregate, "results": results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
