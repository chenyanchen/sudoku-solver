"""Read every upload again with this checkout's release, for the public solve rate.

    RESCORE_TOKEN=... HF_TOKEN=... python -m backend.rescore --version <commit>

Needs DIGIT_CNN_MODEL_PATH, as the web app does, the `data` extra, and the Worker's
ADMIN_TOKEN as RESCORE_TOKEN: the uploads are read from the data lake
(scripts/sync_data.py) and the readings posted to the Worker. The Pages
workflow runs it after each deploy, once scripts/archive_uploads.py has moved
the new uploads there, so the rate is what the deployed release solves.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.sync_data import Lake, hf_token

from .api.routes import read_image
from .solver.backtracking import solve_givens
from .heap import return_large_frees

API = "https://sudokusolver-api.siliconseries.com"
# Each item is two D1 queries; a Free-plan Worker request may make 50.
BATCH = 20


def call(url: str, token: str, body: dict | None = None, method: str | None = None) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        # Cloudflare refuses urllib's default User-Agent.
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "sudoku-solver-rescore"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="the deployed release, e.g. its git commit")
    parser.add_argument("--api", default=API)
    args = parser.parse_args()
    token = os.environ["RESCORE_TOKEN"]
    return_large_frees()

    admin = f"{args.api}/api/v1/admin"
    lake = Lake(hf_token())
    keys = sorted(lake.files("uploads/"))  # uploads/<sha256>.<ext>
    started = time.perf_counter()
    stored, items = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / Path(key).name for key in keys]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lake.download, keys, paths))
        for i, (key, path) in enumerate(zip(keys, paths), 1):
            # Decoded as uploads are (cv2.imdecode applies the EXIF orientation).
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            start = time.perf_counter()
            reading = read_image(image) if image is not None else None
            latency_ms = (time.perf_counter() - start) * 1000.0
            result = reading.digits if reading else None
            items.append({
                "image_sha256": key.removeprefix("uploads/").split(".")[0],
                "detector": reading.detector_name if reading else None,
                "status": solve_givens(result.grid).status if result else None,
                "grid": result.grid if result else None,
                "latency_ms": latency_ms,
                "ocr_model": result.metadata["model_version"] if result else None,
            })
            if len(items) == BATCH or i == len(keys):
                stored += json.loads(call(f"{admin}/rescores", token, {"version": args.version, "items": items}))["stored"]
                items = []
    stats = json.loads(call(f"{args.api}/api/v1/stats", token))
    print(f"rescored {len(keys)} images with {args.version} in {time.perf_counter() - started:.0f} s"
          f" ({stored} stored); solved {stats['solved']} of {stats['total']} ({stats['percentage']}%)")
    # An image the Worker has no reading for is not stored; most missing means a wrong token or API.
    if stored < len(keys) // 2:
        raise SystemExit(f"only {stored} of {len(keys)} rescores stored")


if __name__ == "__main__":
    main()
