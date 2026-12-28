"""Pydantic models for API requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SudokuGrid(BaseModel):
    """A Sudoku grid."""

    cells: list[list[int]] = Field(
        description="9x9 or 16x16 grid (0 for empty cells; in a 16x16 grid 10-16 are the letters A-G)"
    )

    class Config:
        json_schema_extra = {
            "example": [
                [5, 3, 0, 0, 7, 0, 0, 0, 0],
                [6, 0, 0, 1, 9, 5, 0, 0, 0],
                [0, 9, 8, 0, 0, 0, 0, 6, 0],
                [8, 0, 0, 0, 6, 0, 0, 0, 3],
                [4, 0, 0, 8, 0, 3, 0, 0, 1],
                [7, 0, 0, 0, 2, 0, 0, 0, 6],
                [0, 6, 0, 0, 0, 0, 2, 8, 0],
                [0, 0, 0, 4, 1, 9, 0, 0, 5],
                [0, 0, 0, 0, 8, 0, 0, 7, 9],
            ]
        }


class SolveRequest(BaseModel):
    """Request to solve a Sudoku grid."""

    grid: SudokuGrid = Field(description="The Sudoku puzzle to solve")


class SolveResponse(BaseModel):
    """Response from solving a Sudoku."""

    success: bool = Field(description="Whether the puzzle was solved")
    original: list[list[int]] = Field(description="Original grid")
    solved: list[list[int]] | None = Field(description="Solved grid (if successful)")
    message: str = Field(description="Status message")
    status: str = Field(description="solved, ambiguous (several solutions), no_solution or invalid")
    undetermined: list[list[int]] | None = Field(
        default=None,
        description="When ambiguous: the [row, col] of every empty cell whose value differs "
        "between solutions (null if that could not be settled in time)",
    )
    conflicts: list[list[int]] | None = Field(
        default=None,
        description="When invalid: the [row, col] of every given that is in its row, column or box twice "
        "(null if this is no 9x9 or 16x16 grid)",
    )


class RecognizeResponse(BaseModel):
    """Response from recognizing a Sudoku grid in an image."""

    success: bool = Field(description="Whether recognition was successful")
    message: str = Field(description="Status message")
    grid: list[list[int]] | None = Field(
        default=None, description="Recognized 9x9 or 16x16 grid (0 for empty cells, 10-16 for A-G)"
    )
    detected_image: str | None = Field(
        default=None, description="Base64 encoded detected grid image"
    )
    detector_name: str | None = Field(
        default=None, description="Grid detector that found the puzzle"
    )
    ocr_confidence: float | None = Field(
        default=None, description="Average OCR confidence"
    )
    ocr_engine: str | None = Field(
        default=None, description="OCR engine used for recognition"
    )
    ocr_model_version: str | None = Field(
        default=None, description="OCR model version"
    )
    ocr_latency_ms: float | None = Field(
        default=None, description="OCR stage latency in milliseconds"
    )
    status: str | None = Field(
        default=None, description="What the solver says of the givens: unique, ambiguous (several solutions) or unsolvable"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    cnn_model_loaded: bool | None = Field(
        default=None, description="Whether CNN OCR model is loaded and ready"
    )
    cnn_model_version: str | None = Field(
        default=None, description="Loaded CNN OCR model version"
    )
