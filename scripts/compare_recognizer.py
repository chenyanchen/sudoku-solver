"""Read images with the Python pipeline and with the browser's (recognizer/).

Prints every image whose reading differs; exits nonzero if a labeled image or
a solution does. Images are decoded once, by OpenCV, so that only the
pipelines are compared.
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

from scripts._paths import resolve_image_path

from backend.api.routes import read_image


class Recognizer:
    """The TypeScript recognizer, run in Node on decoded images."""

    def __init__(self) -> None:
        # The same models as the Python side, which reads them from the environment.
        models = [f"--{flag}={Path(os.environ[env]).resolve()}" for flag, env in (
            ("digit", "CNN_MODEL_PATH"), ("digit16", "CNN16_MODEL_PATH"), ("corner", "CORNER_CNN_MODEL_PATH"),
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
    parser.add_argument("--labels", type=Path, default=REPO_ROOT / "data" / "labels" / "sudoku_labels.json")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--skip-missing", action="store_true",
                        help="only the labeled images on disk (CI: most are in the data lake, not in git)")
    args = parser.parse_args()

    labeled = {path.resolve() for path in labeled_images(args.labels, args.skip_missing)}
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
        theirs = browser["recognition"] if browser else {"grid": None, "status": None, "solution": None}
        ours = {
            key: getattr(python.recognition, key) if python else None for key in ("grid", "status", "solution")
        }
        results[str(path)] = {"python_ms": python_ms, "browser_ms": reply["ms"], "python": ours, "browser": theirs}
        if ours["grid"] == theirs["grid"] and ours["status"] == theirs["status"]:
            same += 1
            continue
        is_labeled = path.resolve() in labeled
        failed |= is_labeled or ours["solution"] != theirs["solution"]
        detectors = [reading and (reading["detector"] if isinstance(reading, dict) else reading.detector_name)
                     for reading in (python, browser)]
        print(f"{path.name}: {ours['status']} ({detectors[0]}) -> {theirs['status']} ({detectors[1]})"
              f"{', labeled' if is_labeled else ''}{'' if ours['solution'] == theirs['solution'] else ', SOLUTION DIFFERS'}",
              flush=True)
    recognizer.close()
    print(f"{same} of {len(results)} read the same")
    for key in ("python_ms", "browser_ms"):
        print(key, np.percentile([r[key] for r in results.values()], [50, 90, 99, 100]).round().tolist())
    if args.output_json:
        args.output_json.write_text(json.dumps(results))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
