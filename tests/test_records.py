"""Public solve-rate records and the upload endpoints that feed them."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app
from backend.records import Records

ROOT = Path(__file__).resolve().parents[1]
GRID = [[0] * 9 for _ in range(9)]


def _add(records, image, status, givens=0):
    grid = [[1 if r * 9 + c < givens else 0 for c in range(9)] for r in range(9)]
    return records.add(image, (10, 20), "opencv" if status else None, status,
                       grid if status else None, 1.0, "v")


def test_stats_count_each_image_by_its_latest_reading(tmp_path):
    records = Records(tmp_path)
    _add(records, b"a", "unsolvable")
    _add(records, b"a", "unique")     # re-uploaded after a model release
    _add(records, b"b", None)         # no grid found
    _add(records, b"c", "ambiguous", givens=17)  # an ambiguous puzzle: one solution is shown
    _add(records, b"d", "unsolvable")
    _add(records, b"e", "ambiguous", givens=16)  # a partial grid, or no Sudoku at all
    assert records.stats() == {"solved": 2, "total": 5, "percentage": 40.0}



def test_readings_stored_as_solved_become_unique(tmp_path):
    _add(Records(tmp_path), b"a", "solved")  # status name before 2026-10-15
    records = Records(tmp_path)
    assert records._db.execute("SELECT status FROM readings").fetchall() == [("unique",)]
    assert records.stats()["solved"] == 1

def test_a_corrected_reading_is_not_solved(tmp_path):
    records = Records(tmp_path)
    token = _add(records, b"a", "unique")
    assert records.correct(token, GRID)  # confirmed unchanged
    assert records.stats()["solved"] == 1
    fixed = [row[:] for row in GRID]
    fixed[0][0] = 5
    assert records.correct(token, fixed)
    assert records.stats()["solved"] == 0
    assert not records.correct("unknown", fixed)


def test_images_are_kept_once_per_content_and_within_budget(tmp_path):
    records = Records(tmp_path, max_image_bytes=10)
    _add(records, b"\xff\xd8\xffyes", "unique")
    _add(records, b"\xff\xd8\xffyes", None)  # the same image again
    assert [p.suffix for p in records.images_dir.iterdir()] == [".jpg"]
    _add(records, b"\x89PNG" + b"x" * 20, "unique")  # over budget
    assert len(list(records.images_dir.iterdir())) == 1


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SUDOKU_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(routes, "_RECORDS", None)
    monkeypatch.setattr(routes, "_RECOGNIZE_LIMIT", routes._RateLimit(3))
    with TestClient(app) as c:
        yield c


def _upload(client, name="IMG_8695.jpg"):
    data = (ROOT / "data/raw/images" / name).read_bytes()
    return client.post("/api/v1/sudoku:recognize", files={"image": (name, data, "image/jpeg")})


def test_upload_is_recorded_and_feedback_counts(client, tmp_path):
    body = _upload(client).json()
    assert body["unique"] and body["token"]
    assert client.get("/api/v1/stats").json() == {"solved": 1, "total": 1, "percentage": 100.0}
    assert len(list((tmp_path / "images").iterdir())) == 1

    labels = json.loads((ROOT / "data/labels/sudoku_labels.json").read_text())
    wrong = [row[:] for row in labels["IMG_8695.jpg"]]
    wrong[0][0] = 0 if wrong[0][0] else 1
    r = client.post("/api/v1/sudoku:feedback", json={"token": body["token"], "grid": {"cells": wrong}})
    assert r.status_code == 200 and r.json() == {"stored": True}
    assert client.get("/api/v1/stats").json()["solved"] == 0
    assert client.post("/api/v1/sudoku:feedback", json={"token": "x", "grid": {"cells": wrong}}).status_code == 404


def test_uploads_are_rate_limited(client):
    for _ in range(3):
        assert _upload(client, "sudoku_7.jpg").status_code == 200
    assert _upload(client, "sudoku_7.jpg").status_code == 429


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 1000)
    assert _upload(client).status_code == 413


def test_a_newer_rescore_replaces_the_latest_reading(tmp_path):
    records = Records(tmp_path)
    _add(records, b"a", "unsolvable")
    _add(records, b"b", "unique")
    token = _add(records, b"c", "unique")
    records.correct(token, [[1] * 9 for _ in range(9)])  # the uploader fixed a misread
    sha = {k: __import__("hashlib").sha256(k).hexdigest() for k in (b"a", b"b", b"c")}
    assert records.stats()["solved"] == 1
    records.add_rescore(sha[b"a"], "r2", "opencv", "unique", GRID, 1.0, "v2")      # now solved
    records.add_rescore(sha[b"b"], "r2", "opencv", "unsolvable", GRID, 1.0, "v2")  # a regression shows
    records.add_rescore(sha[b"c"], "r2", "opencv", "unique", GRID, 1.0, "v2")      # read again, unaided
    assert records.stats() == {"solved": 2, "total": 3, "percentage": 66.7}
    _add(records, b"b", "unique")  # an upload after the rescore is the latest outcome again
    assert records.stats()["solved"] == 3


def test_rescore_posts_each_upload_to_the_worker(tmp_path, monkeypatch, capsys):
    from backend import rescore
    image = (ROOT / "data/raw/images/IMG_8695.jpg").read_bytes()
    (tmp_path / f"{__import__('hashlib').sha256(image).hexdigest()}.jpg").write_bytes(image)
    calls = []

    def call(url, token, body=None):
        calls.append((url, token, body))
        return {"stored": len(body["items"])} if body else {"solved": 1, "total": 1, "percentage": 100.0}

    monkeypatch.setattr(rescore, "_call", call)
    monkeypatch.setenv("RESCORE_TOKEN", "t")
    monkeypatch.setattr("sys.argv", ["rescore", "--version", "r2", "--images", str(tmp_path), "--api", "http://w"])
    rescore.main()
    assert "rescored 1 images with r2" in capsys.readouterr().out
    (url, token, body), _ = calls
    assert (url, token, body["version"]) == ("http://w/api/v1/admin/rescores", "t", "r2")
    assert body["items"][0]["status"] == "unique"
