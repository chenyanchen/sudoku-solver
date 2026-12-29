"""Pydantic models for API requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SudokuGrid(BaseModel):
    """A Sudoku grid."""

    cells: list[list[int]] = Field(
        description="6x6, 9x9 or 16x16 grid (0 for blanks; in a 16x16 grid 10-16 are the letters A-G)"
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


class CageModel(BaseModel):
    """A killer's cage: different digits that add up to a sum."""

    cells: list[tuple[int, int]] = Field(description="The [row, col] of its cells")
    total: int = Field(description="The sum of its digits")


class RulesModel(BaseModel):
    """What a variant adds to rows and columns; without either it is a classic Sudoku."""

    cages: list[CageModel] = Field(default=[], description="A killer's cages")
    regions: list[list[int]] | None = Field(default=None, description="A jigsaw's regions: for each cell, which it is in")


class SolveRequest(BaseModel):
    """Request to solve a Sudoku grid."""

    grid: SudokuGrid = Field(description="The Sudoku puzzle to solve")
    rules: RulesModel | None = Field(default=None, description="Cages and regions, for a killer or a jigsaw")


class SolveResponse(BaseModel):
    """Response from solving a Sudoku."""

    success: bool = Field(description="Whether the puzzle was solved")
    original: list[list[int]] = Field(description="Original grid")
    solved: list[list[int]] | None = Field(description="Solved grid (if successful)")
    message: str = Field(description="Status message")
    status: str = Field(description="How many solutions the puzzle has: unique, ambiguous (several) or unsolvable")
    undetermined: list[list[int]] | None = Field(
        default=None,
        description="When ambiguous: the [row, col] of every blank whose value differs "
        "between solutions (null if that could not be settled in time)",
    )
    conflicts: list[list[int]] | None = Field(
        default=None,
        description="When unsolvable: the [row, col] of every given that is in its row, column or box twice; "
        "empty if none is",
    )
    doubtful: list[int] | None = Field(
        default=None, description="When unsolvable: the cages, by their place in the request, whose sum no digits reach",
    )


class RecognizeResponse(BaseModel):
    """Response from recognizing a Sudoku grid in an image."""

    success: bool = Field(description="Whether recognition was successful")
    message: str = Field(description="Status message")
    grid: list[list[int]] | None = Field(
        default=None, description="Recognized 6x6, 9x9 or 16x16 grid (0 for blanks, 10-16 for A-G)"
    )
    detected_image: str | None = Field(
        default=None, description="Base64 encoded detected grid image"
    )
    detector_name: str | None = Field(
        default=None, description="Grid detector that found the puzzle"
    )
    confidence: float | None = Field(
        default=None, description="Average confidence of the givens"
    )
    digit_cnn_version: str | None = Field(
        default=None, description="Version of the Digit CNN that read the grid"
    )
    digits_latency_ms: float | None = Field(
        default=None, description="Time the digits took to read, in milliseconds"
    )
    rules: RulesModel | None = Field(
        default=None, description="Cages and regions, if the image shows any; null if they could not be made out"
    )
    status: str | None = Field(
        default=None, description="What the solver says of the givens: unique, ambiguous (several solutions) or unsolvable"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    digit_cnn_loaded: bool | None = Field(
        default=None, description="Whether the Digit CNN is loaded and ready"
    )
    digit_cnn_version: str | None = Field(
        default=None, description="Version of the loaded Digit CNN"
    )
