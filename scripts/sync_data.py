"""Sync dataset images and assets with the data lake, a private Hugging Face dataset.

Hugging Face, not R2, because R2's 10 GB free tier is shared with the site: R2
only holds new uploads until scripts/archive_uploads.py moves them here.

Layout (4 isolated prefixes) of <token's user>/sudoku-solver-data:
    uploads/<sha256>.<ext>     Online uploads, as uploaded (scripts/archive_uploads.py)
                               <-> data/production/images/
    datasets/train/<relpath>   Training images referenced by sudoku_labels.json
                               and sudoku16_labels.json (including local/*)
                               <-> data/raw/images/
    datasets/testset/<relpath> Independent test set referenced by
                               data/testset/labels.json (strictly isolated)
                               <-> data/testset/
    assets/<dir>.tar           One directory of synthetic data, fonts or archived
                               runs. One file, because a free account may make
                               5,000 downloads per 5 minutes.
                               <-> data/assets/<dir>/

Needs huggingface_hub (the `data` extra) and HF_TOKEN from the environment, else
from the macOS keychain:
    security add-generic-password -s sudoku-solver-hf -a HF_TOKEN -w

Usage:
    uv run --extra data python scripts/sync_data.py status --split train
    uv run --extra data python scripts/sync_data.py push --split train --dry-run
    uv run --extra data python scripts/sync_data.py pull --split uploads
    uv run --extra data python scripts/sync_data.py pull --split assets/synth_corner_v3
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "testset", "uploads")
REPO_NAME = "sudoku-solver-data"
KEYCHAIN_SERVICE = "sudoku-solver-hf"
COMMIT_FILES = 500


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token and sys.platform == "darwin":
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", "HF_TOKEN", "-w"],
            capture_output=True, text=True,
        )
        token = proc.stdout.strip() if proc.returncode == 0 else ""
    if not token:
        raise SystemExit(
            "HF_TOKEN is not set and not in the keychain; add it with:\n"
            f"  security add-generic-password -s {KEYCHAIN_SERVICE} -a HF_TOKEN -w"
        )
    return token


class Lake:
    """The dataset repo: list, download and upload files by key."""

    def __init__(self, token: str):
        # Read on import. Its default, 10 seconds, is less than a commit of large files takes.
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)
        self.repo = f"{self.api.whoami()['name']}/{REPO_NAME}"

    def files(self, prefix: str) -> dict[str, tuple[str, int]]:
        """{key: (hash, size)} under `prefix`: SHA-256 of LFS files, else the git blob id."""
        from huggingface_hub.errors import EntryNotFoundError

        try:
            tree = list(self.api.list_repo_tree(
                self.repo, path_in_repo=prefix.rstrip("/"), recursive=True, repo_type="dataset"))
        except EntryNotFoundError:
            return {}
        return {f.path: (f.lfs.sha256 if f.lfs else f.blob_id, f.size) for f in tree if hasattr(f, "size")}

    def download(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".sync-") as tmp:
            path = self.api.hf_hub_download(self.repo, key, repo_type="dataset", local_dir=tmp)
            os.replace(path, dest)

    def upload(self, files: dict[str, Path], message: str) -> None:
        from huggingface_hub import CommitOperationAdd

        # The dataset holds visitors' photos: never write to it if it has become public.
        if not self.api.dataset_info(self.repo).private:
            raise SystemExit(f"{REPO_NAME} is not private; nothing uploaded")
        items = sorted(files.items())
        for i in range(0, len(items), COMMIT_FILES):
            batch = [CommitOperationAdd(path_in_repo=key, path_or_fileobj=str(path))
                     for key, path in items[i : i + COMMIT_FILES]]
            self.api.create_commit(self.repo, batch, commit_message=message, repo_type="dataset")


def _label_keys(path: Path) -> list[str]:
    if not path.exists():
        return []
    return sorted(json.loads(path.read_text(encoding="utf-8")).keys())


def resolve_split(split: str, repo_root: Path = REPO_ROOT) -> tuple[str, Path, list[str] | None]:
    """Return (key prefix, local_root, manifest_relpaths_or_None).

    For `train` and `testset`, the manifest comes strictly from the Git-tracked
    labels JSONs, enforcing zero overlap between training and test sets.
    For `uploads`, every file under the directory/prefix is synced.
    """
    data_dir = repo_root / "data"
    if split == "train":
        train_keys = sorted(
            set(_label_keys(data_dir / "labels" / "sudoku_labels.json"))
            | set(_label_keys(data_dir / "labels" / "sudoku16_labels.json"))
        )
        test_names = {Path(k).name for k in _label_keys(data_dir / "testset" / "labels.json")}
        overlap = {Path(k).name for k in train_keys} & test_names
        if overlap:
            raise RuntimeError(f"Train/testset overlap detected: {sorted(overlap)[:5]}")
        return "datasets/train/", data_dir / "raw" / "images", train_keys
    if split == "testset":
        test_keys = _label_keys(data_dir / "testset" / "labels.json")
        return "datasets/testset/", data_dir / "testset", test_keys
    if split == "uploads":
        return "uploads/", data_dir / "production" / "images", None
    raise ValueError(f"Unknown split: {split!r}")


def asset_dir(split: str, repo_root: Path = REPO_ROOT) -> Path | None:
    """The directory of an `assets/<dir>` split; None for the other splits."""
    if not split.startswith("assets/"):
        return None
    if ".." in split or not split.removeprefix("assets/").strip("/"):
        raise ValueError(f"Unknown split: {split!r}")
    return repo_root / "data" / split


def _local_files(local_root: Path, manifest: list[str] | None) -> dict[str, Path]:
    if manifest is not None:
        return {rel: local_root / rel for rel in manifest if (local_root / rel).is_file()}
    if not local_root.exists():
        return {}
    return {
        p.relative_to(local_root).as_posix(): p
        for p in sorted(local_root.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }


def _same(path: Path, remote: tuple[str, int] | None) -> bool:
    if remote is None or not path.is_file() or path.stat().st_size != remote[1]:
        return False
    data = path.read_bytes()
    if len(remote[0]) == 64:
        return hashlib.sha256(data).hexdigest() == remote[0]
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == remote[0]


def pack(directory: Path, tar_path: Path) -> None:
    """The directory as a tar with the same bytes for the same files."""
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
        for rel, path in _local_files(directory, None).items():
            info = tarfile.TarInfo(rel)
            data = path.read_bytes()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _sync_asset(lake: Lake, action: str, directory: Path, split: str, dry_run: bool) -> dict[str, int]:
    key = f"{split.rstrip('/')}.tar"
    remote = lake.files(key.rsplit("/", 1)[0]).get(key)
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "asset.tar"
        local = _local_files(directory, None)
        if local:
            pack(directory, tar_path)
        same = _same(tar_path, remote)
        result = {"local": len(local), "remote": int(remote is not None), "same": int(same)}
        if action == "status" or dry_run or same:
            return result
        if action == "push":
            if not local:
                raise SystemExit(f"{directory} has no files")
            lake.upload({key: tar_path}, f"push {split}")
        else:
            if remote is None:
                raise SystemExit(f"{key} is not in the data lake")
            lake.download(key, tar_path)
            directory.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path) as tar:
                tar.extractall(directory, filter="data")
        return {**result, "same": 1}


def sync_push(lake: Lake, split: str, repo_root: Path = REPO_ROOT, dry_run: bool = False) -> dict[str, int]:
    if directory := asset_dir(split, repo_root):
        return _sync_asset(lake, "push", directory, split, dry_run)
    prefix, local_root, manifest = resolve_split(split, repo_root)
    files = _local_files(local_root, manifest)
    remote = lake.files(prefix)
    changed = {prefix + rel: path for rel, path in files.items() if not _same(path, remote.get(prefix + rel))}
    if changed and not dry_run:
        lake.upload(changed, f"push {split}")
    return {
        "uploaded": len(changed),
        "skipped": len(files) - len(changed),
        "missing_local": len(manifest) - len(files) if manifest is not None else 0,
        "remote_total": len(remote.keys() | (set() if dry_run else changed.keys())),
    }


def sync_pull(
    lake: Lake, split: str, repo_root: Path = REPO_ROOT, dry_run: bool = False, workers: int = 8,
) -> dict[str, int]:
    if directory := asset_dir(split, repo_root):
        return _sync_asset(lake, "pull", directory, split, dry_run)
    prefix, local_root, manifest = resolve_split(split, repo_root)
    remote = lake.files(prefix)
    wanted = manifest if manifest is not None else [key.removeprefix(prefix) for key in remote]
    targets = [rel for rel in wanted if prefix + rel in remote]
    changed = [rel for rel in targets if not _same(local_root / rel, remote[prefix + rel])]
    if not dry_run:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda rel: lake.download(prefix + rel, local_root / rel), changed))
    return {
        "downloaded": len(changed),
        "skipped": len(targets) - len(changed),
        "missing_remote": len(wanted) - len(targets),
        "remote_total": len(remote),
    }


def sync_status(lake: Lake, split: str, repo_root: Path = REPO_ROOT) -> dict[str, int]:
    if directory := asset_dir(split, repo_root):
        return _sync_asset(lake, "status", directory, split, dry_run=True)
    prefix, local_root, manifest = resolve_split(split, repo_root)
    files = _local_files(local_root, manifest)
    remote = lake.files(prefix)
    local = {prefix + rel: path for rel, path in files.items()}
    return {
        "manifest": len(manifest) if manifest is not None else len(files),
        "local": len(local),
        "remote": len(remote),
        "local_only": len(local.keys() - remote.keys()),
        "remote_only": len(remote.keys() - local.keys()),
        "different": sum(not _same(local[key], remote[key]) for key in local.keys() & remote.keys()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync sudoku-solver datasets with the Hugging Face data lake.")
    parser.add_argument("action", choices=("status", "push", "pull"))
    parser.add_argument("--split", required=True, help=f"{', '.join(SPLITS)}, or one directory of assets: assets/<dir>")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="Downloads at once")
    args = parser.parse_args(argv)

    lake = Lake(hf_token())
    if args.action == "status":
        result = sync_status(lake, args.split)
    elif args.action == "push":
        result = sync_push(lake, args.split, dry_run=args.dry_run)
    else:
        result = sync_pull(lake, args.split, dry_run=args.dry_run, workers=args.workers)

    tag = " (dry-run)" if args.dry_run else ""
    print(f"[{args.action}:{args.split}{tag}] " + " ".join(f"{k}={v}" for k, v in result.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
