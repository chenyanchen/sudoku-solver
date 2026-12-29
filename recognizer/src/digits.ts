// Port of backend/cv/digits.py, extract_cells (backend/cv/cell_extractor.py) and DigitCnn.

import type { Mat } from './cv.ts';
import type { Model } from './model.ts';
import type { Grid } from './solver.ts';

export const CELL_PX = 50; // warped grids are CELL_PX per cell
const MARGIN = 1; // pixels trimmed from each side of a cell, most of a grid line
const CELL = CELL_PX - 2 * MARGIN;

export interface CellPrediction {
  index: number;
  row: number;
  col: number;
  value: number;
  confidence: number;
}

export interface DigitReading {
  grid: Grid; // the givens, as the image shows them
  predictions: CellPrediction[];
}

/** Read a warped size x size BGR grid. */
export async function readDigits(model: Model, warped: Mat, size = 9): Promise<DigitReading> {
  const count = size * size;
  const [logits] = await model(cellPixels(warped.data, size), [count, CELL, CELL, 3]);
  const classes = logits.length / count; // class k is the value k, 0 is blank
  const possible = Math.min(classes, size + 1); // a 9x9 grid holds no letters
  const predictions = Array.from({ length: count }, (_, index) => {
    const row = logits.subarray(index * classes, index * classes + possible);
    const max = Math.max(...row);
    const total = row.reduce((sum, x) => sum + Math.exp(x - max), 0);
    return { index, row: Math.floor(index / size), col: index % size, value: row.indexOf(max), confidence: 1 / total };
  });
  const grid = Array.from({ length: size }, (_, r) => predictions.slice(r * size, (r + 1) * size).map(({ value }) => value));
  return { grid, predictions };
}

/** The pixels of the cells of a warped grid, one cell after the other. */
export function cellPixels(grid: Uint8Array, size: number): Uint8Array {
  const line = CELL * 3;
  const cells = new Uint8Array(size * size * CELL * line);
  let at = 0;
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      for (let y = 0; y < CELL; y++, at += line) {
        const from = ((row * CELL_PX + MARGIN + y) * size * CELL_PX + col * CELL_PX + MARGIN) * 3;
        cells.set(grid.subarray(from, from + line), at);
      }
    }
  }
  return cells;
}
