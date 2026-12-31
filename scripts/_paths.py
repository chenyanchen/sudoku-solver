"""Shared path utilities for training and evaluation scripts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_IMAGE_DIR = REPO_ROOT / "data" / "raw" / "images"
DEFAULT_CORNERS = REPO_ROOT / "data" / "labels" / "sudoku_corners.csv"
# Every labeled image, 9x9 and 16x16: a release must read each one exactly.
GATE_LABELS = [REPO_ROOT / "data" / "labels" / name for name in ("sudoku_labels.json", "sudoku16_labels.json")]
SOURCES = REPO_ROOT / "data" / "sources"  # labels of images from public datasets; see its README.md
SOURCE_IMAGES = REPO_ROOT / "data" / "assets" / "sources_v1"
TRAIN_SOURCES = ("lexski-train",)  # the others measure (data/sources/README.md)
_MAX_CORNER_REACH = 0.7  # from the image centre: corners up to 0.2 past an edge


def repo_relative(path: Path) -> str:
    """Path relative to the repo (or just its name outside it): records leave no local paths."""
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


def load_corner_labels(path: Path) -> dict[str, np.ndarray]:
    """Read normalized TL/TR/BR/BL labels without relying on ignored image copies."""
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row["image"]
            corners = np.array([
                [float(row[f"x_{corner}"]), float(row[f"y_{corner}"])]
                for corner in ("tl", "tr", "br", "bl")
            ], dtype=np.float32)
            # Normalized; a screenshot may crop the grid, putting corners past its edge.
            if name in result or not np.isfinite(corners).all() or np.any(np.abs(corners - 0.5) > _MAX_CORNER_REACH):
                raise ValueError(f"Duplicate or invalid corner label: {name}")
            result[name] = corners
    return result


def resolve_image_path(image_ref: str, labels_path: Path) -> Path:
    """Locate an image file from a label-relative reference string.

    Searches in order:
      1. Absolute path (if *image_ref* is absolute)
      2. Relative to the labels file directory
      3. Relative to the repository root
      4. Relative to ``data/raw/images/`` (e.g. ``local/x.png``), then by filename there

    Raises ``FileNotFoundError`` when no candidate matches.
    """
    ref = Path(image_ref)
    candidates: list[Path] = []

    if ref.is_absolute():
        candidates.append(ref)
    else:
        candidates.append(labels_path.parent / ref)
        candidates.append(REPO_ROOT / ref)
        candidates.append(DATA_IMAGE_DIR / ref)
        candidates.append(DATA_IMAGE_DIR / ref.name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Image not found. ref={image_ref} searched=[{searched}]")
