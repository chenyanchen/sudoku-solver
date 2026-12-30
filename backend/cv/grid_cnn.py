"""Grid CNN detector: where a Sudoku grid is, which way up, and its size, via ONNX."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from .grid_cnn_arch import SIZES
from .detector import DetectionResult

LOGGER = logging.getLogger(__name__)

DEFAULT_GRID_CNN_MODEL = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "releases"
    / "sudoku_grid_cnn.onnx"
)

INPUT_SIZE = 256  # models exported without a fixed input side
REFINE_MARGIN = 0.25  # of the quad's extent, on each side
PAD_COLOR = (114, 114, 114)  # around the letterboxed image, and past the image's edges in a crop


def crop_around(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(crop, its top left corner in the image): `corners` and a margin, gray past the image's edges.

    find() and training (scripts/train_grid_cnn.py) must cut the same crops.
    """
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    pad = REFINE_MARGIN * max(x1 - x0, y1 - y0)
    h, w = image.shape[:2]
    x0, y0, x1, y1 = int(x0 - pad), int(y0 - pad), int(x1 + pad + 1), int(y1 + pad + 1)
    crop = cv2.copyMakeBorder(
        image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)],
        max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w),
        cv2.BORDER_CONSTANT, value=PAD_COLOR,
    )
    return crop, np.float32([x0, y0])


@dataclass
class GridView:
    """A Sudoku grid as the Grid CNN sees it in an image."""

    corners: np.ndarray  # TL, TR, BR, BL for an upright reader, in image coordinates
    size: int  # cells per side: 6, 9 or 16; 0 when the image shows no grid
    size_prob: float
    turns_prob: float


def reading_order(corners: np.ndarray, turns: int) -> np.ndarray:
    """Corners as the image shows them (TL, TR, BR, BL) -> as an upright reader names them.

    `turns`: which of them is the reader's top left; also how many quarter
    turns clockwise the grid lies from upright.
    """
    return np.roll(corners, -turns, axis=0)


def image_order(corners: np.ndarray) -> tuple[np.ndarray, int]:
    """The inverse of reading_order: (corners as the image shows them, turns). Pixels, not normalized."""
    right = corners[1] + corners[2] - corners[0] - corners[3]  # along the grid's rows
    turns = int(np.rint(np.arctan2(right[1], right[0]) / (np.pi / 2))) % 4
    return np.roll(corners, turns, axis=0), turns


class GridCnn:
    """Finds the Sudoku grid in an image with a small CNN (backend/cv/grid_cnn_arch.py)."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        threads: int = 0,
    ) -> None:
        self._session = None
        self._input_name = ""
        self._input_size = INPUT_SIZE
        self._load_error: Optional[str] = None
        self.last_confidence: float = 0.0

        path = Path(model_path) if model_path else DEFAULT_GRID_CNN_MODEL
        self._load_model(path, threads)

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _load_model(self, path: Path, threads: int) -> None:
        if not path.exists():
            self._load_error = f"Grid CNN model not found: {path}"
            return
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False  # as the digit CNN's: it keeps its peak
        options.intra_op_num_threads = threads  # 0: one per core
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        if isinstance(model_input.shape[-1], int):  # (batch, 3, side, side)
            self._input_size = model_input.shape[-1]
        LOGGER.info("Grid CNN detector loaded: %s", path.name)

    def detect(self, image: np.ndarray) -> DetectionResult | None:
        view = self.find(image)
        if view is None or not view.size:
            return None
        return DetectionResult(corners=view.corners, detector_name="grid_cnn")

    def find(self, image: np.ndarray) -> GridView | None:
        """The grid in `image`; None if the corners found are no quad.

        The model sees the whole image, then a crop around the corners it found.
        In the crop the grid fills most of the input: its corners are closer and
        its digits large enough to tell which way up they are. The crop goes on
        past the image's edges, in gray: a corner that a screenshot cut off lies
        out there. Both views vote on the size and on the turns.
        """
        whole = self._see(image)
        if whole is None:
            return None
        corners, turns, sizes = whole
        crop, offset = crop_around(image, corners)
        close = self._see(crop)
        if close is not None:
            corners, turns, sizes = close[0] + offset, (turns + close[1]) / 2, (sizes + close[2]) / 2
        turn, size = int(turns.argmax()), int(sizes.argmax())
        return GridView(reading_order(corners, turn), SIZES[size], float(sizes[size]), float(turns[turn]))

    def _see(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(corners as the image shows them, turns, sizes) of one pass, or None if the corners are no convex quad."""
        h_orig, w_orig = image.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(image)

        raw, turns, sizes = (np.asarray(output)[0] for output in self._session.run(
            ["corners", "turns", "size"], {self._input_name: blob}))
        # From [0, 1] in the letterboxed input back to the image.
        corners_raw = (raw.reshape(4, 2) * self._input_size - np.float32([pad_x, pad_y])) / np.float32(scale)
        corners = np.clip(corners_raw, 0, np.float32([w_orig - 1, h_orig - 1]))
        if not np.isfinite(corners_raw).all() or not cv2.isContourConvex(corners):
            return None
        self.last_confidence = self._geometric_confidence(corners_raw, corners, w_orig, h_orig)
        return corners, turns, sizes

    @staticmethod
    def _geometric_confidence(
        corners_raw: np.ndarray, corners_clipped: np.ndarray, img_w: int, img_h: int
    ) -> float:
        """Derive a [0, 1] ranking score from geometric sanity of predicted corners.

        This is not a calibrated confidence. It is only a sorting signal for
        active learning: out-of-bounds and border-hugging quads should rank
        lower for manual review.  Callers reject non-convex quads beforehand.
        """
        width = max(float(img_w), 1.0)
        height = max(float(img_h), 1.0)

        overshoot = np.column_stack(
            [
                np.maximum(-corners_raw[:, 0], 0.0) + np.maximum(corners_raw[:, 0] - (img_w - 1), 0.0),
                np.maximum(-corners_raw[:, 1], 0.0) + np.maximum(corners_raw[:, 1] - (img_h - 1), 0.0),
            ]
        )
        overshoot_norm = overshoot / np.array([width, height], dtype=np.float32)
        in_bounds_score = max(0.0, 1.0 - float(np.mean(np.linalg.norm(overshoot_norm, axis=1))) / 0.10)

        min_border_dist = np.minimum.reduce(
            [
                corners_clipped[:, 0],
                corners_clipped[:, 1],
                (img_w - 1) - corners_clipped[:, 0],
                (img_h - 1) - corners_clipped[:, 1],
            ]
        )
        min_dim = max(min(width, height), 1.0)
        edge_margin = float(np.min(min_border_dist)) / min_dim
        edge_margin_score = float(np.clip(edge_margin / 0.05, 0.0, 1.0))

        return round(float(0.45 * in_bounds_score + 0.35 + 0.20 * edge_margin_score), 4)

    def _preprocess(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Letterbox resize to the model's input side, return (blob, scale, pad_x, pad_y)."""
        size = self._input_size
        h, w = image.shape[:2]
        scale = size / max(h, w)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (size - new_w) / 2.0
        pad_y = (size - new_h) / 2.0
        top = int(round(pad_y - 0.1))
        left = int(round(pad_x - 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, size - new_h - top,
            left, size - new_w - left,
            cv2.BORDER_CONSTANT, value=PAD_COLOR,
        )

        # HWC BGR → CHW RGB, float32 [0, 1]
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return blob[np.newaxis], scale, float(left), float(top)
