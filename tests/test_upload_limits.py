"""The server's upload endpoint, for local use: bounded in size and rate."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "_RECOGNIZE_LIMIT", routes._RateLimit(3))
    with TestClient(app) as c:
        yield c


def _upload(client, name="IMG_8695.jpg"):
    data = (ROOT / "data/raw/images" / name).read_bytes()
    return client.post("/api/v1/sudoku:recognize", files={"image": (name, data, "image/jpeg")})


def test_uploads_are_rate_limited(client):
    for _ in range(3):
        assert _upload(client, "sudoku_7.jpg").status_code == 200
    assert _upload(client, "sudoku_7.jpg").status_code == 429


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 1000)
    assert _upload(client).status_code == 413
