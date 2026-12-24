"""Sync dataset images and assets with a Cloudflare R2 (S3-compatible) data lake.

Zero third-party dependencies (stdlib AWS SigV4 + urllib) so it runs identically
on macOS, CI, and Google Colab.

Bucket layout (4 isolated prefixes):
    uploads/<sha256>.<ext>     Online uploads written by the Cloudflare Worker
                               <-> data/production/images/
    datasets/train/<relpath>   Training images referenced by sudoku_labels.json
                               and sudoku16_labels.json (including local/*)
                               <-> data/raw/images/
    datasets/testset/<relpath> Independent test set referenced by
                               data/testset/labels.json (strictly isolated)
                               <-> data/testset/
    assets/<relpath>           Font packs, archived mlruns, checkpoints
                               <-> data/assets/

Environment variables:
    R2_ACCOUNT_ID          Cloudflare account ID (derives R2_ENDPOINT)
    R2_ENDPOINT            Optional override, e.g. https://<id>.r2.cloudflarestorage.com
    R2_BUCKET              Target bucket name (or pass --bucket)
    R2_ACCESS_KEY_ID       R2 S3 API access key ID
    R2_SECRET_ACCESS_KEY   R2 S3 API secret access key

Usage:
    python scripts/sync_data.py status --split train
    python scripts/sync_data.py push --split train --dry-run
    python scripts/sync_data.py pull --split train
    python scripts/sync_data.py pull --split uploads
    python scripts/sync_data.py pull --split assets/synth_corner_v3
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import hmac
import json
import mimetypes
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "testset", "uploads", "assets")


@dataclass(frozen=True)
class R2Config:
    endpoint: str
    bucket: str
    access_key_id: str
    secret_access_key: str
    region: str = "auto"

    @classmethod
    def from_env(cls, bucket_override: str | None = None) -> R2Config:
        endpoint = os.getenv("R2_ENDPOINT", "").rstrip("/")
        if not endpoint:
            account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
            if account_id:
                endpoint = f"https://{account_id}.r2.cloudflarestorage.com"
        bucket = (bucket_override or os.getenv("R2_BUCKET", "")).strip()
        access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
        secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
        missing = [
            name
            for name, val in (
                ("R2_ENDPOINT or R2_ACCOUNT_ID", endpoint),
                ("R2_BUCKET (or --bucket)", bucket),
                ("R2_ACCESS_KEY_ID", access_key),
                ("R2_SECRET_ACCESS_KEY", secret_key),
            )
            if not val
        ]
        if missing:
            raise SystemExit(f"Missing R2 configuration: {', '.join(missing)}")
        return cls(endpoint=endpoint, bucket=bucket, access_key_id=access_key, secret_access_key=secret_key)


def _rfc3986_quote(value: str, safe: str = "") -> str:
    return urllib.parse.quote(value, safe=safe)


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    return _sign(k_service, "aws4_request")


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class R2Client:
    """Minimal S3-compatible client using AWS Signature Version 4."""

    def __init__(self, config: R2Config, timeout: float = 60.0, max_retries: int = 5, retry_backoff: float = 0.5):
        self.config = config
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        parsed = urllib.parse.urlsplit(config.endpoint)
        self._scheme = parsed.scheme
        self._host = parsed.netloc
        self._base_path = parsed.path.rstrip("/")

    def _request_once(
        self,
        method: str,
        key: str = "",
        query: dict[str, str] | None = None,
        body: bytes = b"",
        content_type: str | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        now = dt.datetime.now(dt.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")

        raw_path = f"{self._base_path}/{self.config.bucket}"
        if key:
            raw_path += "/" + _rfc3986_quote(key.lstrip("/"), safe="/")
        canonical_uri = raw_path if raw_path.startswith("/") else "/" + raw_path

        query_items = sorted((k, v) for k, v in (query or {}).items())
        canonical_querystring = "&".join(
            f"{_rfc3986_quote(k)}={_rfc3986_quote(v)}" for k, v in query_items
        )

        payload_hash = hashlib.sha256(body).hexdigest()
        headers: dict[str, str] = {
            "host": self._host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if content_type:
            headers["content-type"] = content_type

        signed_header_names = sorted(headers)
        canonical_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in signed_header_names)
        signed_headers = ";".join(signed_header_names)

        canonical_request = "\n".join(
            [method, canonical_uri, canonical_querystring, canonical_headers, signed_headers, payload_hash]
        )
        credential_scope = f"{date_stamp}/{self.config.region}/s3/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
            ]
        )
        signature = hmac.new(
            _signing_key(self.config.secret_access_key, date_stamp, self.config.region),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        auth_header = (
            f"AWS4-HMAC-SHA256 Credential={self.config.access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        url = f"{self._scheme}://{self._host}{canonical_uri}"
        if canonical_querystring:
            url += "?" + canonical_querystring

        req_headers = {
            "Authorization": auth_header,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if content_type:
            req_headers["Content-Type"] = content_type

        req = urllib.request.Request(url, data=body if method in ("PUT", "POST") else None, headers=req_headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read()

    def _request(
        self,
        method: str,
        key: str = "",
        query: dict[str, str] | None = None,
        body: bytes = b"",
        content_type: str | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        for attempt in range(self.max_retries + 1):
            try:
                return self._request_once(method, key=key, query=query, body=body, content_type=content_type)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2 ** attempt) + random.uniform(0, 0.25))
                    continue
                raise RuntimeError(f"R2 {method} {key or '/'} failed ({exc.code}): {detail[:400]}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2 ** attempt) + random.uniform(0, 0.25))
                    continue
                raise RuntimeError(f"R2 {method} {key or '/'} failed: {exc}") from exc
        raise AssertionError("unreachable")

    def list_objects(self, prefix: str) -> dict[str, tuple[str, int]]:
        """Return {key: (etag_without_quotes, size_bytes)} under `prefix`."""
        objects: dict[str, tuple[str, int]] = {}
        token: str | None = None
        while True:
            query = {"list-type": "2", "prefix": prefix}
            if token:
                query["continuation-token"] = token
            _, _, xml_bytes = self._request("GET", query=query)
            root = ET.fromstring(xml_bytes)
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag[: root.tag.index("}") + 1]
            for item in root.findall(f"{ns}Contents"):
                k_el = item.find(f"{ns}Key")
                e_el = item.find(f"{ns}ETag")
                s_el = item.find(f"{ns}Size")
                if k_el is not None and k_el.text:
                    etag = (e_el.text or "").strip('"') if e_el is not None else ""
                    size = int(s_el.text) if (s_el is not None and s_el.text) else 0
                    objects[k_el.text] = (etag, size)
            trunc = root.find(f"{ns}IsTruncated")
            if trunc is None or (trunc.text or "").lower() != "true":
                break
            next_el = root.find(f"{ns}NextContinuationToken")
            if next_el is None or not next_el.text:
                break
            token = next_el.text
        return objects

    def get_object(self, key: str) -> bytes:
        _, _, data = self._request("GET", key=key)
        return data

    def put_object(self, key: str, data: bytes, content_type: str | None = None) -> str:
        ctype = content_type or mimetypes.guess_type(key)[0] or "application/octet-stream"
        _, headers, _ = self._request("PUT", key=key, body=data, content_type=ctype)
        return headers.get("etag", "").strip('"')


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_keys(path: Path) -> list[str]:
    if not path.exists():
        return []
    return sorted(json.loads(path.read_text(encoding="utf-8")).keys())


def resolve_split(split: str, repo_root: Path = REPO_ROOT) -> tuple[str, Path, list[str] | None]:
    """Return (r2_prefix, local_root, manifest_relpaths_or_None).

    For `train` and `testset`, the manifest comes strictly from the Git-tracked
    labels JSONs, enforcing zero overlap between training and test sets.
    For `uploads` and `assets`, every file under the directory/prefix is synced.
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
    if split == "assets" or (split.startswith("assets/") and ".." not in split):
        return f"{split}/", data_dir / split, None
    raise ValueError(f"Unknown split: {split!r}")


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


def _needs_sync(local_path: Path, remote_entry: tuple[str, int] | None) -> bool:
    if remote_entry is None:
        return True
    etag, remote_size = remote_entry
    if not local_path.is_file():
        return True
    if local_path.stat().st_size != remote_size:
        return True
    if etag and "-" not in etag:
        return _md5_file(local_path) != etag
    return False


def sync_push(
    client: R2Client,
    split: str,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    workers: int = 8,
) -> dict[str, int]:
    prefix, local_root, manifest = resolve_split(split, repo_root)
    files = _local_files(local_root, manifest)
    remote = client.list_objects(prefix)
    missing_local = len(manifest) - len(files) if manifest is not None else 0

    to_upload: list[tuple[str, Path]] = []
    skipped = 0
    for rel, path in files.items():
        key = prefix + rel
        if _needs_sync(path, remote.get(key)):
            to_upload.append((key, path))
        else:
            skipped += 1

    if not dry_run and to_upload:
        def _upload(item: tuple[str, Path]) -> str:
            key, path = item
            client.put_object(key, path.read_bytes())
            return key

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_upload, to_upload):
                pass

    return {
        "uploaded": len(to_upload),
        "skipped": skipped,
        "missing_local": missing_local,
        "remote_total": len(remote) + (len(to_upload) if not dry_run else 0),
    }


def sync_pull(
    client: R2Client,
    split: str,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    workers: int = 8,
) -> dict[str, int]:
    prefix, local_root, manifest = resolve_split(split, repo_root)
    remote = client.list_objects(prefix)

    if manifest is not None:
        targets = [rel for rel in manifest if (prefix + rel) in remote]
        missing_remote = len(manifest) - len(targets)
    else:
        targets = sorted(k[len(prefix):] for k in remote if k.startswith(prefix) and len(k) > len(prefix))
        missing_remote = 0

    to_download: list[tuple[str, Path]] = []
    skipped = 0
    for rel in targets:
        key = prefix + rel
        dest = local_root / rel
        if _needs_sync(dest, remote.get(key)):
            to_download.append((key, dest))
        else:
            skipped += 1

    if not dry_run and to_download:
        def _download(item: tuple[str, Path]) -> str:
            key, dest = item
            data = client.get_object(key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return key

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_download, to_download):
                pass

    return {
        "downloaded": len(to_download),
        "skipped": skipped,
        "missing_remote": missing_remote,
        "remote_total": len(remote),
    }


def sync_status(client: R2Client, split: str, repo_root: Path = REPO_ROOT) -> dict[str, int]:
    prefix, local_root, manifest = resolve_split(split, repo_root)
    files = _local_files(local_root, manifest)
    remote = client.list_objects(prefix)
    local_keys = {prefix + rel for rel in files}
    remote_keys = set(remote.keys())
    return {
        "manifest": len(manifest) if manifest is not None else len(files),
        "local": len(local_keys),
        "remote": len(remote_keys),
        "local_only": len(local_keys - remote_keys),
        "remote_only": len(remote_keys - local_keys),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync sudoku-solver datasets with Cloudflare R2.")
    parser.add_argument("action", choices=("status", "push", "pull"))
    parser.add_argument("--split", required=True, help=f"{', '.join(SPLITS)}, or one directory of assets: assets/<dir>")
    parser.add_argument("--bucket", default=None, help="Override R2_BUCKET")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    client = R2Client(R2Config.from_env(args.bucket))
    if args.action == "status":
        result = sync_status(client, args.split)
    elif args.action == "push":
        result = sync_push(client, args.split, dry_run=args.dry_run, workers=args.workers)
    else:
        result = sync_pull(client, args.split, dry_run=args.dry_run, workers=args.workers)

    tag = " (dry-run)" if args.dry_run else ""
    print(f"[{args.action}:{args.split}{tag}] " + " ".join(f"{k}={v}" for k, v in result.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
