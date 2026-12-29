"""Read images with the Python pipeline and with the browser's (recognizer/).

Prints every image whose reading differs; exits nonzero if a labeled image's
does. Images are decoded once, by OpenCV, so that only the pipelines are compared.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import GATE_LABELS, resolve_image_path

from backend.api.routes import read_image
from backend.solver.backtracking import Rules


def comparable(rules: Rules | None) -> dict | None:
    """Rules as the browser's recognizer writes them; None: lines and sums that do not fit together."""
    if rules is None:
        return None
    cages = [{"cells": [list(cell) for cell in cage.cells], "total": cage.total} for cage in rules.cages]
    return ({"cages": cages} if cages else {}) | ({"regions": [list(row) for row in rules.regions]} if rules.regions else {})


class Recognizer:
    """The TypeScript recognizer, run in Node on decoded images."""

    def __init__(self) -> None:
        # The same models as the Python side, which reads them from the environment.
        models = [f"--{flag}={Path(os.environ[env]).resolve()}" for flag, env in (
            ("digit", "DIGIT_CNN_MODEL_PATH"), ("grid", "GRID_CNN_MODEL_PATH"), ("cage", "CAGE_CNN_MODEL_PATH"),
        ) if os.getenv(env)]
        self._process = subprocess.Popen(
            ["node", str(REPO_ROOT / "recognizer" / "src" / "serve.ts"), *models],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def read(self, image: np.ndarray) -> dict:
        height, width = image.shape[:2]
        self._process.stdin.write(struct.pack("<III", width, height, image.nbytes))
        self._process.stdin.write(np.ascontiguousarray(image).data)
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("the recognizer exited")
        return json.loads(line)

    def close(self) -> None:
        self._process.stdin.close()
        self._process.wait()


def labeled_images(labels: Path, skip_missing: bool = False) -> list[Path]:
    paths = []
    for name in json.loads(labels.read_text()):
        try:
            paths.append(resolve_image_path(name, labels))
        except FileNotFoundError:
            if not skip_missing:
                raise
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path, help="default: every labeled image")
    parser.add_argument("--labels", nargs="+", type=Path, default=GATE_LABELS)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--skip-missing", action="store_true",
                        help="only the labeled images on disk (CI: most are in the data lake, not in git)")
    args = parser.parse_args()

    labeled = {path.resolve() for labels in args.labels for path in labeled_images(labels, args.skip_missing)}
    paths = args.images or sorted(labeled)
    recognizer = Recognizer()
    results, same, failed = {}, 0, False
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        start = time.perf_counter()
        python = read_image(image)
        python_ms = (time.perf_counter() - start) * 1000
        reply = recognizer.read(image)
        browser = reply["reading"]
        ours = python.digits.grid if python else None
        theirs = browser["digits"]["grid"] if browser else None
        results[str(path)] = {"python_ms": python_ms, "browser_ms": reply["ms"], "python": ours, "browser": theirs}
        our_rules = comparable(python.rules) if python else None
        their_rules = browser["rules"] if browser else None
        results[str(path)] |= {"python_rules": our_rules, "browser_rules": their_rules}
        if ours == theirs and our_rules == their_rules:
            same += 1
            continue
        is_labeled = path.resolve() in labeled
        failed |= is_labeled
        if ours == theirs:
            differs = f"rules {our_rules} -> {their_rules}"
        elif ours and theirs and len(ours) == len(theirs):
            differs = [(r + 1, c + 1, a, b) for r, rows in enumerate(zip(ours, theirs))
                       for c, (a, b) in enumerate(zip(*rows)) if a != b]
        else:
            differs = " -> ".join(f"{len(grid)}x{len(grid)}" if grid else "no grid" for grid in (ours, theirs))
        print(f"{path.name}{' (labeled)' if is_labeled else ''}: {differs}", flush=True)
    recognizer.close()
    print(f"{same} of {len(results)} read the same")
    for key in ("python_ms", "browser_ms"):
        print(key, np.percentile([r[key] for r in results.values()], [50, 90, 99, 100]).round().tolist())
    if args.output_json:
        args.output_json.write_text(json.dumps(results))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
