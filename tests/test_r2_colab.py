"""Tests for R2 data-lake sync, D1 SQL export, and Linux/Colab font discovery."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
import urllib.parse
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from backend.records import Records
from scripts import export_d1_sql, sync_data, synth_16x16_grids, synth_corner_data


class _MockS3Handler(http.server.BaseHTTPRequestHandler):
    store: dict[str, bytes] = {}
    auth_headers: list[str] = []
    fail_puts_remaining: int = 0

    def log_message(self, format, *args):  # noqa: A002
        return

    def _split_key(self) -> tuple[str, str]:
        parsed = urllib.parse.urlsplit(self.path)
        parts = parsed.path.lstrip("/").split("/", 1)
        bucket = parts[0]
        key = urllib.parse.unquote(parts[1]) if len(parts) > 1 else ""
        return bucket, key

    def do_GET(self):  # noqa: N802
        self.auth_headers.append(self.headers.get("Authorization", ""))
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        _, key = self._split_key()
        if query.get("list-type") == ["2"]:
            prefix = query.get("prefix", [""])[0]
            items = []
            for k in sorted(self.store):
                if k.startswith(prefix):
                    data = self.store[k]
                    etag = hashlib.md5(data).hexdigest()
                    items.append(
                        f"<Contents><Key>{escape(k)}</Key><ETag>\"{etag}\"</ETag>"
                        f"<Size>{len(data)}</Size></Contents>"
                    )
            body = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                "<IsTruncated>false</IsTruncated>"
                + "".join(items)
                + "</ListBucketResult>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if key not in self.store:
            self.send_response(404)
            self.end_headers()
            return
        data = self.store[key]
        self.send_response(200)
        self.send_header("ETag", f'"{hashlib.md5(data).hexdigest()}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_PUT(self):  # noqa: N802
        self.auth_headers.append(self.headers.get("Authorization", ""))
        _, key = self._split_key()
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        if type(self).fail_puts_remaining > 0:
            type(self).fail_puts_remaining -= 1
            body = b"<Error><Code>InternalError</Code></Error>"
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.store[key] = data
        self.send_response(200)
        self.send_header("ETag", f'"{hashlib.md5(data).hexdigest()}"')
        self.end_headers()


@pytest.fixture
def mock_r2():
    handler = type("BoundS3Handler", (_MockS3Handler,), {"store": {}, "auth_headers": [], "fail_puts_remaining": 0})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    cfg = sync_data.R2Config(
        endpoint=f"http://{host}:{port}",
        bucket="sudoku-data",
        access_key_id="AKIA_TEST",
        secret_access_key="SECRET_TEST",
    )
    try:
        yield sync_data.R2Client(cfg, retry_backoff=0.01), handler
    finally:
        server.shutdown()
        server.server_close()


def _make_fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "data/labels").mkdir(parents=True)
    (tmp_path / "data/raw/images/local").mkdir(parents=True)
    (tmp_path / "data/testset/images").mkdir(parents=True)
    (tmp_path / "data/production/images").mkdir(parents=True)

    (tmp_path / "data/labels/sudoku_labels.json").write_text(
        json.dumps({"a.jpg": [[0] * 9] * 9, "local/b.png": [[0] * 9] * 9})
    )
    (tmp_path / "data/labels/sudoku16_labels.json").write_text(
        json.dumps({"local/c16.jpg": [[0] * 16] * 16})
    )
    (tmp_path / "data/testset/labels.json").write_text(
        json.dumps({"images/t1.jpg": [[0] * 9] * 9})
    )
    (tmp_path / "data/raw/images/a.jpg").write_bytes(b"img-a")
    (tmp_path / "data/raw/images/local/b.png").write_bytes(b"img-b")
    (tmp_path / "data/raw/images/local/c16.jpg").write_bytes(b"img-c16")
    (tmp_path / "data/testset/images/t1.jpg").write_bytes(b"img-t1")
    (tmp_path / "data/production/images/abc123.jpg").write_bytes(b"upload-1")
    return tmp_path


def test_r2_sync_roundtrip_and_isolation(mock_r2, tmp_path):
    client, handler = mock_r2
    src = _make_fake_repo(tmp_path / "src")

    # Push train & testset separately.
    res_train = sync_data.sync_push(client, "train", repo_root=src)
    assert res_train == {"uploaded": 3, "skipped": 0, "missing_local": 0, "remote_total": 3}
    assert sorted(handler.store) == [
        "datasets/train/a.jpg",
        "datasets/train/local/b.png",
        "datasets/train/local/c16.jpg",
    ]
    assert all(h.startswith("AWS4-HMAC-SHA256 Credential=AKIA_TEST/") for h in handler.auth_headers)

    # Re-push skips unchanged files by MD5 ETag.
    assert sync_data.sync_push(client, "train", repo_root=src)["skipped"] == 3

    # Push testset into isolated prefix.
    res_test = sync_data.sync_push(client, "testset", repo_root=src)
    assert res_test["uploaded"] == 1
    assert "datasets/testset/images/t1.jpg" in handler.store

    # Fresh Colab checkout pulls ONLY train; testset stays untouched.
    colab = tmp_path / "colab"
    (colab / "data/labels").mkdir(parents=True)
    (colab / "data/testset").mkdir(parents=True)
    for rel in (
        "data/labels/sudoku_labels.json",
        "data/labels/sudoku16_labels.json",
        "data/testset/labels.json",
    ):
        (colab / rel).write_text((src / rel).read_text())

    pulled = sync_data.sync_pull(client, "train", repo_root=colab)
    assert pulled == {"downloaded": 3, "skipped": 0, "missing_remote": 0, "remote_total": 3}
    assert (colab / "data/raw/images/local/b.png").read_bytes() == b"img-b"
    assert not (colab / "data/testset/images/t1.jpg").exists()

    # Pull uploads prefix.
    sync_data.sync_push(client, "uploads", repo_root=src)
    assert sync_data.sync_pull(client, "uploads", repo_root=colab)["downloaded"] == 1
    assert (colab / "data/production/images/abc123.jpg").read_bytes() == b"upload-1"


def test_r2_sync_retries_transient_500(mock_r2):
    client, handler = mock_r2
    handler.fail_puts_remaining = 2
    etag = client.put_object("uploads/retry.jpg", b"hello")
    assert etag == hashlib.md5(b"hello").hexdigest()
    assert handler.store["uploads/retry.jpg"] == b"hello"
    assert handler.fail_puts_remaining == 0


def test_r2_sync_refuses_train_testset_overlap(tmp_path):
    repo = _make_fake_repo(tmp_path)
    (repo / "data/testset/labels.json").write_text(json.dumps({"images/a.jpg": [[0] * 9] * 9}))
    with pytest.raises(RuntimeError, match="overlap"):
        sync_data.resolve_split("train", repo_root=repo)


def test_export_d1_sql_produces_d1_safe_idempotent_inserts(tmp_path):
    records = Records(tmp_path)
    grid = [[0] * 9 for _ in range(9)]
    token = records.add(b"\xff\xd8\xffimg", (100, 200), "opencv", "unique", grid, 12.5, "20261123.1")
    fixed = [row[:] for row in grid]
    fixed[0][0] = 7
    records.correct(token, fixed)
    sha = hashlib.sha256(b"\xff\xd8\xffimg").hexdigest()
    records.add_rescore(sha, "v2", "opencv", "unique", grid, 10.0, "20261123.1")

    sql = export_d1_sql.export_sql(tmp_path / "records.sqlite3")
    assert "BEGIN" not in sql and "COMMIT" not in sql
    assert sql.count("INSERT OR IGNORE INTO readings") == 1
    assert sql.count("INSERT OR IGNORE INTO corrections") == 1
    assert sql.count("INSERT OR IGNORE INTO rescores") == 1


def test_colab_font_discovery_finds_nested_linux_fonts(tmp_path):
    # Copy an existing system font into a nested Linux-style directory.
    sample = next((Path(f) for f in synth_16x16_grids.SYSTEM_FONTS if Path(f).exists()), None)
    if sample is None:
        pytest.skip("No local system font available to copy")
    nested = tmp_path / "usr_fonts" / "truetype" / "dejavu"
    nested.mkdir(parents=True)
    good = nested / ("DejaVuSans" + sample.suffix)
    held_out = nested / ("Georgia" + sample.suffix)
    good.write_bytes(sample.read_bytes())
    held_out.write_bytes(sample.read_bytes())

    corner_fonts = synth_corner_data.find_fonts(font_dirs=[tmp_path / "usr_fonts"])
    assert good in corner_fonts

    linux_16_fonts = synth_16x16_grids._discover_linux_fonts((tmp_path / "usr_fonts",))
    assert str(good) in linux_16_fonts
    assert str(held_out) not in linux_16_fonts
