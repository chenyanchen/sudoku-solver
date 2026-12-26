"""backend.rescore: each archived upload read again, posted to the Worker."""

import hashlib
import json
from pathlib import Path

from backend import rescore

ROOT = Path(__file__).resolve().parents[1]


def test_rescore_reads_each_upload_from_the_lake_and_posts_its_reading(monkeypatch, capsys):
    image = (ROOT / "data/raw/images/IMG_8695.jpg").read_bytes()
    key = f"uploads/{hashlib.sha256(image).hexdigest()}.jpg"
    replies = {
        "http://w/api/v1/admin/rescores": {"stored": 1},
        "http://w/api/v1/stats": {"solved": 1, "total": 1, "percentage": 100.0},
    }
    posted = []

    def call(url, token, body=None):
        assert token == "t"
        if body:
            posted.append(body)
        return json.dumps(replies[url]).encode()

    class Lake:
        def __init__(self, token):
            assert token == "hf"

        def files(self, prefix):
            assert prefix == "uploads/"
            return {key: (key[8:-4], len(image))}

        def download(self, key_, dest):
            assert key_ == key
            dest.write_bytes(image)

    monkeypatch.setattr(rescore, "call", call)
    monkeypatch.setattr(rescore, "Lake", Lake)
    monkeypatch.setenv("HF_TOKEN", "hf")
    monkeypatch.setenv("RESCORE_TOKEN", "t")
    monkeypatch.setattr("sys.argv", ["rescore", "--version", "r2", "--api", "http://w"])
    rescore.main()
    assert "rescored 1 images with r2" in capsys.readouterr().out
    (body,) = posted
    assert body["version"] == "r2" and body["items"][0]["image_sha256"] == key[8:-4]
    assert body["items"][0]["status"] == "unique"
