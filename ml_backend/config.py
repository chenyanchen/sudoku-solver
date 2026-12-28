from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

_corner_cnn = None
_digit_cnn = None

_DIGIT_CNN_ENV = "DIGIT_CNN_MODEL_PATH"
_CORNER_CNN_ENV = "CORNER_CNN_MODEL_PATH"


def validate_backend_model_env() -> tuple[Path, Path]:
    digit_cnn_path = os.getenv(_DIGIT_CNN_ENV)
    corner_cnn_path = os.getenv(_CORNER_CNN_ENV)

    missing = [
        name
        for name, value in ((_DIGIT_CNN_ENV, digit_cnn_path), (_CORNER_CNN_ENV, corner_cnn_path))
        if not value
    ]
    if missing:
        raise RuntimeError(
            "ML Backend requires explicit release model paths: " + ", ".join(missing)
        )

    digit_cnn = Path(digit_cnn_path)
    corner_cnn = Path(corner_cnn_path)
    for path, env_name in ((digit_cnn, _DIGIT_CNN_ENV), (corner_cnn, _CORNER_CNN_ENV)):
        if not path.exists():
            raise RuntimeError(f"{env_name} points to a missing file: {path}")
        meta_path = _meta_path(path)
        if not meta_path.exists():
            raise RuntimeError(
                f"Release metadata file is missing for {env_name}: {meta_path}"
            )

    return digit_cnn, corner_cnn


def _meta_path(model_path: Path) -> Path:
    """The sidecar sits next to the release file, not the canonical symlink."""
    return model_path.resolve().with_suffix(".meta.json")


def read_release_metadata(model_path: Path) -> dict[str, Any]:
    meta_path = _meta_path(model_path)
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Release metadata file is missing: {meta_path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Release metadata file is invalid JSON: {meta_path}"
        ) from exc

    version = (
        payload.get("model_version")
        or payload.get("release_version")
        or payload.get("version")
    )
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError(f"Release metadata file has no model version: {meta_path}")
    payload["model_version"] = version.strip()
    return payload


def current_release_versions() -> tuple[str, str]:
    digit_cnn_path, corner_cnn_path = validate_backend_model_env()
    digit_cnn_version = read_release_metadata(digit_cnn_path)["model_version"]
    corner_cnn_version = read_release_metadata(corner_cnn_path)["model_version"]
    return digit_cnn_version, corner_cnn_version


def get_ls_url() -> str:
    return os.getenv("LABEL_STUDIO_URL", "http://localhost:8080")


def get_ls_access_token() -> str:
    token = os.getenv("LABEL_STUDIO_API_KEY", "")
    if not token:
        return ""
    if not token.startswith("eyJ"):
        return token

    body = json.dumps({"refresh": token}).encode()
    req = urllib.request.Request(
        f"{get_ls_url()}/api/token/refresh", data=body, method="POST"
    )
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["access"]


def get_corner_cnn():
    global _corner_cnn
    if _corner_cnn is None:
        from backend.cv.corner_cnn import CornerCnn

        _corner_cnn = CornerCnn(model_path=os.getenv(_CORNER_CNN_ENV))
    return _corner_cnn


def get_digit_cnn():
    global _digit_cnn
    if _digit_cnn is None:
        digit_cnn_path, _corner_cnn_path = validate_backend_model_env()
        from backend.cv.digit_cnn import DigitCnn

        _digit_cnn = DigitCnn(model_path=digit_cnn_path)
    return _digit_cnn
