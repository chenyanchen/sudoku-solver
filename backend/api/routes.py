"""API routes for the Sudoku solver application."""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from ..cv.cell_extractor import CELL_PX
from ..cv.corner_cnn_detector import CornerCnnDetector
from ..cv.detector import warp_grid
from ..models.schemas import (
    HealthResponse,
    RecognizeResponse,
    SolveRequest,
    SolveResponse,
)
from ..ocr.cnn_digit_reader import CnnDigitReader
from ..ocr.pipeline import Recognition, recognize
from ..solver.backtracking import SudokuSolver, conflicts, is_grid, is_valid_grid, solve_givens

router = APIRouter()
_CNN_READER: CnnDigitReader | None = None
_CNN16_READER: CnnDigitReader | None = None
_CNN16_DEFAULT = Path(__file__).resolve().parents[2] / "models" / "releases" / "sudoku_16x16_cnn.onnx"
_CORNER_CNN: CornerCnnDetector | None = None
_LOGGER = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Recognition is CPU bound (~50-500 ms); more concurrent requests than cores only queue up.
_RECOGNIZE_SLOTS = threading.BoundedSemaphore(int(os.getenv("SUDOKU_RECOGNIZE_SLOTS", "2")))


class _RateLimit:
    """At most `limit` events per key in a sliding `window` of seconds."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window = limit, window
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._events) > 10_000:  # forget idle clients
                for k in [k for k, q in self._events.items() if not q or now - q[-1] > self.window]:
                    del self._events[k]
            events = self._events[key]
            while events and now - events[0] > self.window:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True


_RECOGNIZE_LIMIT = _RateLimit(int(os.getenv("SUDOKU_RECOGNIZE_PER_MINUTE", "20")))


def image_to_base64(image: np.ndarray) -> str:
    """Convert OpenCV image to base64 string."""
    _, buffer = cv2.imencode(".png", image)
    return base64.b64encode(buffer).decode("utf-8")


def _get_corner_cnn() -> CornerCnnDetector | None:
    global _CORNER_CNN
    if _CORNER_CNN is None:
        _CORNER_CNN = CornerCnnDetector(model_path=os.getenv("CORNER_CNN_MODEL_PATH"))
        if not _CORNER_CNN.is_ready:
            _LOGGER.info("Corner CNN unavailable: %s", _CORNER_CNN.load_error)
    return _CORNER_CNN if _CORNER_CNN.is_ready else None


@dataclass
class GridReading:
    recognition: Recognition
    warped: np.ndarray  # the grid, upright, CELL_PX per cell
    detector_name: str = "corner_cnn"


# Larger images are read at this size. Half the uploads are 12MP photos, and
# their full-resolution copies (34 MB each in colour) were most of the memory
# a reading took; at this size every labeled and uploaded image reads the
# same, at 2048 one does not.
MAX_READ_SIDE = 2560


def fit_for_reading(image: np.ndarray) -> np.ndarray:
    """The image scaled down to MAX_READ_SIDE on its long side, if larger."""
    scale = MAX_READ_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def read_image(image: np.ndarray) -> GridReading | None:
    """Find the grid with the Corner CNN and read its givens; None if it sees no 9x9 or 16x16 grid.

    Where the grid is, which way up and how large come from the image alone.
    Whether the givens have a solution is asked afterwards, by whoever solves them.
    """
    corner_cnn = _get_corner_cnn()
    image = fit_for_reading(image)
    view = corner_cnn.find(image) if corner_cnn else None
    reader = {9: _get_cnn_reader, 16: _get_cnn16_reader}.get(view.size, lambda: None)() if view else None
    if reader is None:
        return None
    warped = warp_grid(image, view.corners, CELL_PX * view.size)
    return GridReading(recognize(reader, warped, view.size), warped)


def _get_cnn_reader() -> CnnDigitReader:
    """Load the CNN reader once; CNN_* env vars override its thresholds."""
    global _CNN_READER
    if _CNN_READER is None:
        overrides: dict[str, float | int] = {
            arg: float(os.environ[env])
            for arg, env in (
                ("blank_threshold", "CNN_BLANK_THRESHOLD"),
                ("digit_threshold", "CNN_DIGIT_THRESHOLD"),
            )
            if env in os.environ
        }
        if "CNN_TOPK_CANDIDATES" in os.environ:
            overrides["top_k_candidates"] = int(os.environ["CNN_TOPK_CANDIDATES"])
        _CNN_READER = CnnDigitReader(os.environ["CNN_MODEL_PATH"], **overrides)
    return _CNN_READER


def _get_cnn16_reader() -> CnnDigitReader | None:
    """The 16x16 OCR model (blank, 1-9, A-G), or None to read 9x9 grids only."""
    global _CNN16_READER
    if _CNN16_READER is None:
        path = Path(os.getenv("CNN16_MODEL_PATH", _CNN16_DEFAULT))
        if not path.exists():
            return None
        _CNN16_READER = CnnDigitReader(path)
    return _CNN16_READER


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        cnn_model_loaded=True,
        cnn_model_version=_get_cnn_reader().model_version,
    )


@router.post("/api/v1/sudoku:solve", response_model=SolveResponse, tags=["Sudoku"])
def solve_sudoku(request: SolveRequest):
    """
    Solve a Sudoku puzzle from a JSON grid.

    Expected JSON format:
    {
        "grid": {
            "cells": [[row1], [row2], ...]
        }
    }
    Where each row is a list of 9 integers (0 for empty), or of 16 for a
    16x16 puzzle (10-16 for the letters A-G).
    """
    grid = request.grid.cells
    if not is_valid_grid(grid):
        return SolveResponse(
            success=False, original=grid, solved=None, message="Invalid Sudoku grid",
            status="invalid", conflicts=[[r, c] for r, c in conflicts(grid)] if is_grid(grid) else None,
        )

    # A puzzle with several solutions is still solved by each of them, but the
    # app it came from accepts only one: the cells that differ between them
    # are reported, so the uploader does not copy a value the app calls a
    # mistake (some apps' hardest puzzles are ambiguous; so is a reading that
    # missed givens).
    solver = SudokuSolver()
    found, count = solver.solve_unique(grid)
    solved = found or solver.solve(grid)
    if solved is None:
        return SolveResponse(
            success=False, original=grid, solved=None, message="Puzzle has no solution",
            status="no_solution",
        )
    # solve_unique counts an exhausted node budget as a second solution; an
    # empty list proves there is none.
    undetermined = solver.undetermined_cells(grid, solved) if count > 1 else []
    if undetermined != []:
        return SolveResponse(
            success=True, original=grid, solved=solved,
            message="Puzzle has several solutions", status="ambiguous",
            undetermined=None if undetermined is None else [[r, c] for r, c in undetermined],
        )

    return SolveResponse(
        success=True, original=grid, solved=solved, message="Puzzle solved successfully",
        status="solved",
    )


@router.post(
    "/api/v1/sudoku:recognize",
    response_model=RecognizeResponse,
    tags=["Sudoku"],
)
def recognize_sudoku(
    request: Request,
    image: UploadFile = File(...),
):
    """Recognize a Sudoku grid from an uploaded image.

    Detects the grid, extracts cells, and runs OCR.
    Returns the recognized grid — call `/api/v1/sudoku:solve` to solve it.
    A plain `def`: FastAPI runs it in a thread pool, so recognition does not
    block the event loop.
    """
    if not _RECOGNIZE_LIMIT.allow(request.client.host if request.client else "-"):
        raise HTTPException(429, "Too many uploads; please wait a minute.")
    contents = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return RecognizeResponse(
            success=False,
            message="Failed to decode image. Please upload a valid image file.",
        )

    shape = img.shape[:2]
    img = fit_for_reading(img)  # not kept at full resolution while it is read
    if not _RECOGNIZE_SLOTS.acquire(timeout=30):
        raise HTTPException(503, "Server busy; please try again.")
    try:
        start = time.perf_counter()
        reading = read_image(img)
        latency_ms = (time.perf_counter() - start) * 1000.0
    finally:
        _RECOGNIZE_SLOTS.release()

    result = reading.recognition if reading else None
    if reading is None:
        return RecognizeResponse(
            success=False,
            message="Could not detect a Sudoku grid in the image.",
        )
    status = solve_givens(result.grid).status
    return RecognizeResponse(
        success=True,
        message=f"Recognized {result.givens} givens",
        grid=result.grid,
        detected_image=image_to_base64(reading.warped),
        detector_name=reading.detector_name,
        ocr_confidence=result.metadata["average_confidence"],
        ocr_engine="cnn",
        ocr_model_version=result.metadata["model_version"],
        ocr_latency_ms=sum(result.timing.values()),
        status=status,
    )
