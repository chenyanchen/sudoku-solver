"""backend.rescore: each upload read again, posted to the Worker."""

import hashlib
import json
from pathlib import Path

from backend import rescore

ROOT = Path(__file__).resolve().parents[1]


def test_rescore_reads_each_upload_from_the_worker_and_posts_its_reading(monkeypatch, capsys):
    image = (ROOT / "data/raw/images/IMG_8695.jpg").read_bytes()
    key = f"uploads/{hashlib.sha256(image).hexdigest()}.jpg"
    replies = {
        "http://w/api/v1/admin/uploads": {"keys": [key]},
        f"http://w/api/v1/admin/{key}": image,
        "http://w/api/v1/admin/rescores": {"stored": 1},
        "http://w/api/v1/stats": {"solved": 1, "total": 1, "percentage": 100.0},
    }
    posted = []

    def call(url, token, body=None):
        assert token == "t"
        if body:
            posted.append(body)
        reply = replies[url]
        return reply if isinstance(reply, bytes) else json.dumps(reply).encode()

    monkeypatch.setattr(rescore, "_call", call)
    monkeypatch.setenv("RESCORE_TOKEN", "t")
    monkeypatch.setattr("sys.argv", ["rescore", "--version", "r2", "--api", "http://w"])
    rescore.main()
    assert "rescored 1 images with r2" in capsys.readouterr().out
    (body,) = posted
    assert body["version"] == "r2" and body["items"][0]["image_sha256"] == key[8:-4]
    assert body["items"][0]["status"] == "unique"
