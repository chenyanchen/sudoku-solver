"""Tests for the data-lake sync, the upload archive, and Linux/Colab font discovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import archive_uploads, sync_data, synth_16x16_grids, synth_grid_cnn_data


class FakeLake:
    """sync_data.Lake over a dict; files are LFS ones, known by their SHA-256."""

    def __init__(self):
        self.store: dict[str, bytes] = {}

    def files(self, prefix):
        return {k: (hashlib.sha256(v).hexdigest(), len(v)) for k, v in self.store.items()
                if k.startswith(prefix.rstrip("/") + "/")}

    def download(self, key, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.store[key])

    def upload(self, files, message):
        self.store.update({key: path.read_bytes() for key, path in files.items()})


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


def test_sync_roundtrip_and_isolation(tmp_path):
    lake = FakeLake()
    src = _make_fake_repo(tmp_path / "src")

    # Push train & testset separately.
    assert sync_data.sync_push(lake, "train", repo_root=src, dry_run=True)["uploaded"] == 3
    assert lake.store == {}
    res_train = sync_data.sync_push(lake, "train", repo_root=src)
    assert res_train == {"uploaded": 3, "skipped": 0, "missing_local": 0, "remote_total": 3}
    assert sorted(lake.store) == [
        "datasets/train/a.jpg",
        "datasets/train/local/b.png",
        "datasets/train/local/c16.jpg",
    ]
    assert sync_data.sync_push(lake, "train", repo_root=src)["skipped"] == 3

    # Push testset into isolated prefix.
    assert sync_data.sync_push(lake, "testset", repo_root=src)["uploaded"] == 1
    assert "datasets/testset/images/t1.jpg" in lake.store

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

    pulled = sync_data.sync_pull(lake, "train", repo_root=colab)
    assert pulled == {"downloaded": 3, "skipped": 0, "missing_remote": 0, "remote_total": 3}
    assert (colab / "data/raw/images/local/b.png").read_bytes() == b"img-b"
    assert not (colab / "data/testset/images/t1.jpg").exists()

    # A changed file of the same size is seen, and pulled again.
    (colab / "data/raw/images/a.jpg").write_bytes(b"img-x")
    assert sync_data.sync_status(lake, "train", repo_root=colab)["different"] == 1
    assert sync_data.sync_pull(lake, "train", repo_root=colab)["downloaded"] == 1

    # Pull uploads prefix.
    sync_data.sync_push(lake, "uploads", repo_root=src)
    assert sync_data.sync_pull(lake, "uploads", repo_root=colab)["downloaded"] == 1
    assert (colab / "data/production/images/abc123.jpg").read_bytes() == b"upload-1"


def test_files_outside_lfs_are_compared_by_git_blob_id(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"hello\n")
    assert sync_data._same(path, ("ce013625030ba8dba906f756967f9e9ca394464a", 6))  # git hash-object
    assert not sync_data._same(path, ("0" * 40, 6))


def test_an_asset_directory_is_one_tar(tmp_path):
    lake = FakeLake()
    src = tmp_path / "src/data/assets/synth"
    (src / "images").mkdir(parents=True)
    (src / "labels.json").write_text("{}")
    (src / "images/1.png").write_bytes(b"one")
    split = "assets/synth"
    assert sync_data.sync_push(lake, split, repo_root=tmp_path / "src")["same"] == 1
    assert list(lake.store) == ["assets/synth.tar"]

    out = tmp_path / "colab"
    assert sync_data.sync_pull(lake, split, repo_root=out, dry_run=True)["same"] == 0
    sync_data.sync_pull(lake, split, repo_root=out)
    assert (out / "data/assets/synth/images/1.png").read_bytes() == b"one"
    # The same files make the same tar, wherever and whenever they were written.
    assert sync_data.sync_status(lake, split, repo_root=out)["same"] == 1
    (out / "data/assets/synth/images/1.png").write_bytes(b"two")
    assert sync_data.sync_status(lake, split, repo_root=out)["same"] == 0

    for bad in ("assets/../labels", "assets/"):
        with pytest.raises(ValueError):
            sync_data.sync_status(lake, bad, repo_root=tmp_path)


def _upload(data: bytes) -> tuple[str, bytes]:
    return f"uploads/{hashlib.sha256(data).hexdigest()}.jpg", data


def test_uploads_leave_r2_only_once_the_lake_has_their_bytes(monkeypatch):
    lake = FakeLake()
    r2 = dict([_upload(b"new"), _upload(b"archived, still in R2"), _upload(b"lost on the way")])
    new, archived, lost = r2
    broken = f"uploads/{'0' * 64}.jpg"
    r2[broken] = b"not what the name says"
    lake.store[archived] = r2[archived]

    def call(url, token, body=None, method=None):
        assert token == "t"
        key = url.removeprefix("http://w/api/v1/admin/")
        if key == "uploads":
            return json.dumps({"keys": list(r2)}).encode()
        return r2.pop(key) if method == "DELETE" else r2[key]

    def upload(files, message):  # the Hub takes all but one
        assert sorted(files) == sorted([new, lost])
        lake.store.update({key: path.read_bytes() for key, path in files.items() if key != lost})

    monkeypatch.setattr(archive_uploads, "call", call)
    monkeypatch.setattr(lake, "upload", upload)
    assert archive_uploads.archive(lake, "http://w", "t") == {"in_r2": 4, "copied": 2, "moved": 2, "left": 2}
    assert sorted(r2) == sorted([lost, broken])
    assert lake.store[new] == b"new"


def test_sync_refuses_train_testset_overlap(tmp_path):
    repo = _make_fake_repo(tmp_path)
    (repo / "data/testset/labels.json").write_text(json.dumps({"images/a.jpg": [[0] * 9] * 9}))
    with pytest.raises(RuntimeError, match="overlap"):
        sync_data.resolve_split("train", repo_root=repo)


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

    corner_fonts = synth_grid_cnn_data.find_fonts(font_dirs=[tmp_path / "usr_fonts"])
    assert good in corner_fonts

    linux_16_fonts = synth_16x16_grids._discover_linux_fonts((tmp_path / "usr_fonts",))
    assert str(good) in linux_16_fonts
    assert str(held_out) not in linux_16_fonts
