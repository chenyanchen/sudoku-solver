"""Move the site's new uploads from R2 to the data lake (scripts/sync_data.py).

    RESCORE_TOKEN=... HF_TOKEN=... python -m scripts.archive_uploads

The Worker keeps new images in R2, whose free tier is small and shared. Each
image is copied to the private Hugging Face dataset as it was uploaded, and
leaves R2 only once the dataset lists it with the SHA-256 it is named by.
.github/workflows/archive.yml runs it weekly, and pages.yml before a rescore.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.rescore import API, call
from scripts.sync_data import Lake, hf_token


def _sha(key: str) -> str:
    return key.removeprefix("uploads/").split(".")[0]  # uploads/<sha256>.<ext>


def archive(lake: Lake, api: str, token: str) -> dict[str, int]:
    admin = f"{api}/api/v1/admin"
    keys = json.loads(call(f"{admin}/uploads", token))["keys"]

    def archived() -> set[str]:
        return {key for key, (digest, _) in lake.files("uploads/").items() if digest == _sha(key)}

    new = sorted(set(keys) - archived())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool:
        def fetch(key: str) -> Path | None:
            data = call(f"{admin}/{key}", token)
            if hashlib.sha256(data).hexdigest() != _sha(key):
                print(f"left in R2, its bytes are not what its name says: {key}")
                return None
            path = Path(tmp) / Path(key).name
            path.write_bytes(data)
            return path

        files = {key: path for key, path in zip(new, pool.map(fetch, new)) if path}
        if files:
            lake.upload(files, f"archive {len(files)} uploads")
        done = sorted(set(keys) & archived())  # what the dataset lists now, not what was sent
        list(pool.map(lambda key: call(f"{admin}/{key}", token, method="DELETE"), done))
    return {"in_r2": len(keys), "copied": len(files), "moved": len(done), "left": len(keys) - len(done)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=API)
    args = parser.parse_args()
    result = archive(Lake(hf_token()), args.api, os.environ["RESCORE_TOKEN"])
    print("[archive] " + " ".join(f"{k}={v}" for k, v in result.items()))
    if result["left"]:
        raise SystemExit(f"{result['left']} uploads are still in R2")


if __name__ == "__main__":
    main()
