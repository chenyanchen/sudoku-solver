"""Read every upload again with this checkout's release, for the public solve rate.

    RESCORE_TOKEN=... python -m backend.rescore --version <commit>

Needs CNN_MODEL_PATH, as the web app does, and the Worker's ADMIN_TOKEN as
RESCORE_TOKEN: the uploads are read from the Worker and the readings posted
back to it. The Pages workflow runs it after each deploy, so the rate is what
the deployed release solves.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import cv2
import numpy as np

from .api.routes import read_image
from .heap import return_large_frees

API = "https://sudokusolver-api.siliconseries.com"
# Each item is two D1 queries; a Free-plan Worker request may make 50.
BATCH = 20


def _call(url: str, token: str, body: dict | None = None) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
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
    keys = json.loads(_call(f"{admin}/uploads", token))["keys"]  # uploads/<sha256>.<ext>
    started = time.perf_counter()
    stored, items = 0, []
    for i, key in enumerate(keys, 1):
        # Decoded as uploads are (cv2.imdecode applies the EXIF orientation).
        image = cv2.imdecode(np.frombuffer(_call(f"{admin}/{key}", token), np.uint8), cv2.IMREAD_COLOR)
        start = time.perf_counter()
        reading = read_image(image) if image is not None else None
        latency_ms = (time.perf_counter() - start) * 1000.0
        result = reading.recognition if reading else None
        items.append({
            "image_sha256": key.removeprefix("uploads/").split(".")[0],
            "detector": reading.detector_name if reading else None,
            "status": result.status if result else None,
            "grid": result.grid if result else None,
            "latency_ms": latency_ms,
            "ocr_model": result.metadata["model_version"] if result else None,
        })
        if len(items) == BATCH or i == len(keys):
            stored += json.loads(_call(f"{admin}/rescores", token, {"version": args.version, "items": items}))["stored"]
            items = []
    stats = json.loads(_call(f"{args.api}/api/v1/stats", token))
    print(f"rescored {len(keys)} images with {args.version} in {time.perf_counter() - started:.0f} s"
          f" ({stored} stored); solved {stats['solved']} of {stats['total']} ({stats['percentage']}%)")
    # An image the Worker has no reading for is not stored; most missing means a wrong token or API.
    if stored < len(keys) // 2:
        raise SystemExit(f"only {stored} of {len(keys)} rescores stored")


if __name__ == "__main__":
    main()
