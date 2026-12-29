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
from ..cv.cage_cnn import DEFAULT_CAGE_CNN_MODEL, CageCnn, rules_shown
from ..cv.cage_cnn_arch import SIZES as CAGE_SIZES
from ..cv.grid_cnn import GridCnn
from ..cv.detector import warp_grid
from ..models.schemas import (
    CageModel,
    HealthResponse,
    RecognizeResponse,
    RulesModel,
    SolveRequest,
    SolveResponse,
)
from ..cv.digit_cnn import DigitCnn
from ..cv.digits import DigitReading, read_digits
from ..solver.backtracking import (
    AMBIGUOUS, CLASSIC, SIZES, UNIQUE, UNSOLVABLE, Cage, Rules, SudokuSolver, conflicts, doubtful_cages, is_grid,
    is_rules, solve_givens,
)

router = APIRouter()
_DIGIT_CNN: DigitCnn | None = None
_GRID_CNN: GridCnn | None = None
_CAGE_CNN: CageCnn | None = None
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


def _get_grid_cnn() -> GridCnn | None:
    global _GRID_CNN
    if _GRID_CNN is None:
        _GRID_CNN = GridCnn(model_path=os.getenv("GRID_CNN_MODEL_PATH"))
        if not _GRID_CNN.is_ready:
            _LOGGER.info("Grid CNN unavailable: %s", _GRID_CNN.load_error)
    return _GRID_CNN if _GRID_CNN.is_ready else None


@dataclass
class GridReading:
    digits: DigitReading
    warped: np.ndarray  # the grid, upright, CELL_PX per cell
    rules: Rules | None = CLASSIC  # None: lines and sums that do not fit together
    detector_name: str = "grid_cnn"

    @property
    def status(self) -> str:
        """What the solver says; rules that could not be made out leave nothing to solve by."""
        return solve_givens(self.digits.grid, self.rules).status if self.rules else UNSOLVABLE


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
    """Find the grid with the Grid CNN, read its givens and its rules; None if it sees no grid of one of SIZES.

    Where the grid is, which way up and how large come from the image alone.
    Whether the givens have a solution is asked afterwards, by whoever solves them.
    """
    grid_cnn = _get_grid_cnn()
    image = fit_for_reading(image)
    view = grid_cnn.find(image) if grid_cnn else None
    if view is None or view.size not in SIZES:
        return None
    warped = warp_grid(image, view.corners, CELL_PX * view.size)
    rules = rules_shown(*_get_cage_cnn().read(image, view.corners, view.size)) if view.size in CAGE_SIZES else CLASSIC
    return GridReading(read_digits(_get_digit_cnn(), warped, view.size), warped, rules)


def _get_cage_cnn() -> CageCnn:
    """Load the Cage CNN once."""
    global _CAGE_CNN
    if _CAGE_CNN is None:
        _CAGE_CNN = CageCnn(Path(os.getenv("CAGE_CNN_MODEL_PATH", DEFAULT_CAGE_CNN_MODEL)))
    return _CAGE_CNN


def _get_digit_cnn() -> DigitCnn:
    """Load the Digit CNN once."""
    global _DIGIT_CNN
    if _DIGIT_CNN is None:
        _DIGIT_CNN = DigitCnn(os.environ["DIGIT_CNN_MODEL_PATH"])
    return _DIGIT_CNN


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        digit_cnn_loaded=True,
        digit_cnn_version=_get_digit_cnn().model_version,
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
    Where each row is a list of 9 integers (0 for empty), of 6 for a 6x6
    puzzle, or of 16 for a 16x16 one (10-16 for the letters A-G).
    """
    grid = request.grid.cells
    if not is_grid(grid):
        raise HTTPException(422, "Not a 6x6, 9x9 or 16x16 grid.")
    rules = CLASSIC
    if request.rules:
        cages = tuple(Cage(tuple(cage.cells), cage.total) for cage in request.rules.cages)
        rules = Rules(cages, request.rules.regions and tuple(map(tuple, request.rules.regions)))
        if not is_rules(rules, len(grid)):
            raise HTTPException(422, "Invalid cages or regions")
    repeated, doubtful = conflicts(grid, rules), doubtful_cages(grid, rules.cages)
    if repeated or doubtful:
        return SolveResponse(
            success=False, original=grid, solved=None, status=UNSOLVABLE,
            message="Givens repeat in a row, column or box" if repeated else "No digits add up to the sum of a cage",
            conflicts=[[r, c] for r, c in repeated], doubtful=doubtful,
        )

    # A puzzle with several solutions is still solved by each of them, but the
    # app it came from accepts only one: the cells that differ between them
    # are reported, so the uploader does not copy a value the app calls a
    # mistake (some apps' hardest puzzles are ambiguous; so is a reading that
    # missed givens).
    solver = SudokuSolver(rules=rules)
    found, count = solver.solve_unique(grid)
    solved = found or solver.solve(grid)
    if solved is None:
        return SolveResponse(
            success=False, original=grid, solved=None, message="Puzzle has no solution",
            status=UNSOLVABLE, conflicts=[], doubtful=[],
        )
    # solve_unique counts an exhausted node budget as a second solution; an
    # empty list proves there is none.
    undetermined = solver.undetermined_cells(grid, solved) if count > 1 else []
    if undetermined != []:
        return SolveResponse(
            success=True, original=grid, solved=solved,
            message="Puzzle has several solutions", status=AMBIGUOUS,
            undetermined=None if undetermined is None else [[r, c] for r, c in undetermined],
        )

    return SolveResponse(
        success=True, original=grid, solved=solved, message="Puzzle solved successfully",
        status=UNIQUE,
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

    Finds the grid and reads its digits.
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

    result = reading.digits if reading else None
    if reading is None:
        return RecognizeResponse(
            success=False,
            message="Could not detect a Sudoku grid in the image.",
        )
    return RecognizeResponse(
        success=True,
        message=f"Recognized {result.givens} givens",
        grid=result.grid,
        detected_image=image_to_base64(reading.warped),
        detector_name=reading.detector_name,
        confidence=result.metadata["average_confidence"],
        digit_cnn_version=result.metadata["model_version"],
        digits_latency_ms=sum(result.timing.values()),
        rules=reading.rules and RulesModel(
            cages=[CageModel(cells=list(cage.cells), total=cage.total) for cage in reading.rules.cages],
            regions=reading.rules.regions and [list(row) for row in reading.rules.regions],
        ),
        status=reading.status,
    )
