"""Cell extraction from a warped Sudoku grid."""

import cv2
import numpy as np

CELL_PX = 50  # warped grids are CELL_PX per cell: 300x300 for 6x6, 450x450 for 9x9, 800x800 for 16x16
MARGIN = 1  # pixels trimmed from each side of a cell, most of a grid line


def extract_cells(grid_image: np.ndarray, size: int = 9) -> np.ndarray:
    """The cells of a warped size x size BGR grid, row by row: (size * size, 48, 48, 3).

    These pixels are what the Digit CNN sees, in training and in use.
    """
    side = CELL_PX * size
    if grid_image.shape[:2] != (side, side):
        grid_image = cv2.resize(grid_image, (side, side))
    cells = grid_image.reshape(size, CELL_PX, size, CELL_PX, 3).swapaxes(1, 2)
    inside = slice(MARGIN, CELL_PX - MARGIN)
    return cells[:, :, inside, inside].reshape(size * size, CELL_PX - 2 * MARGIN, CELL_PX - 2 * MARGIN, 3)
