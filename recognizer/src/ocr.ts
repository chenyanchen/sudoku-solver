// Port of prepare_grid_for_ocr and ocr_cells (backend/ocr/pipeline.py),
// clean_cell (backend/cv/cell_extractor.py) and CnnDigitReader.

import { crop, inverted, morph, ones, opencv, scoped, toGray, type Mat, type Scope } from './cv.ts';
import type { Model } from './model.ts';
import { rint } from './numeric.ts';
import type { Grid } from './solver.ts';

export const CELL_PX = 50; // warped grids are CELL_PX per cell
const CELL = 48; // cell side after the default 1px margin; also the CNN's input
// Median digit height / cell side is 0.48-0.69 across the training grids;
// screenshots with small fonts (~0.35-0.40) are read poorly until zoomed in.
const SMALL_DIGIT_HEIGHT = 0.45;
const TRAIN_DIGIT_HEIGHT = 0.55;
const ZOOMED_DIGIT_THRESHOLD = 0.3;
// Pencil marks are about half as tall as the digits of their grid.
const PENCIL_MARK_HEIGHT = 0.6;
const BLANK_THRESHOLD = 0.65;
const DIGIT_THRESHOLD = 0.55;
const TOP_CANDIDATES = 4;
const MIN_PUZZLE_GIVENS = 17; // no 9x9 puzzle with fewer has a unique solution
// Below this blank probability a cell read as blank holds a digit in a font
// the CNN is unsure of; across the labeled grids every such cell was a digit.
const INKED_BLANK_PROB = 0.05;

export interface CellPrediction {
  index: number;
  row: number;
  col: number;
  value: number;
  confidence: number;
  candidates: [digit: number, prob: number][];
}

export interface Recognition {
  grid: Grid; // the givens, as the image shows them
  predictions: CellPrediction[];
}

/** Read a warped size x size grid. */
export async function recognize(model: Model, warped: Mat, size = 9): Promise<Recognition> {
  const { cells, zoomed } = scoped((s) => cleanedCells(s, binarized(s, warped), size));
  // Zoomed digits are outside the training distribution: accept lower confidence.
  return fillInkedBlanks(await readCells(model, cells, size, zoomed ? ZOOMED_DIGIT_THRESHOLD : DIGIT_THRESHOLD));
}

/** Give blank-read cells with ink their top candidate, at its confidence. */
export function fillInkedBlanks(read: Recognition): Recognition {
  const grid = read.grid.map((row) => row.slice());
  const predictions = read.predictions.map((pred) => {
    if (pred.value !== 0 || pred.confidence >= INKED_BLANK_PROB || !pred.candidates.length) return pred;
    const [value, confidence] = pred.candidates[0];
    grid[pred.row][pred.col] = value;
    return { ...pred, value, confidence };
  });
  return { grid, predictions };
}

/** A warped grid binarized against local lighting, dark on white. A dark grid is
 * inverted only if that leaves less ink: a dim photo of a light page is dark
 * too, but inverted, its empty cells turn into ink. */
function binarized(s: Scope, warped: Mat): Mat {
  const gray = toGray(s, warped);
  const binary = thresholded(s, gray);
  if (mean(gray.data) > 128) return binary;
  const inverse = thresholded(s, inverted(s, gray));
  // Both are 0 or 255, so the brighter one has less ink.
  return mean(inverse.data) > mean(binary.data) ? inverse : binary;
}

function thresholded(s: Scope, gray: Mat): Mat {
  const cv = opencv();
  const blurred = s.mat();
  cv.GaussianBlur(gray, blurred, new cv.Size(3, 3), 0);
  const binary = s.mat();
  cv.adaptiveThreshold(blurred, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 31, 8);
  return binary;
}

interface Cell {
  clean: Uint8Array;
  likelyBlank: boolean;
  recheck: () => Uint8Array;
}

function cleanedCells(s: Scope, binary: Mat, size: number): { cells: Cell[]; zoomed: boolean } {
  const heights = digitHeights(binary, size).sort((a, b) => a - b);
  let margin = 1;
  let zoomed = false;
  if (heights.length >= 5) {
    // Where most cells hold pencil marks, their height is not the digits': it
    // zoomed in on the marks until they read as digits.
    const digit = medianOf(heights.slice(-MIN_PUZZLE_GIVENS));
    const height = medianOf(heights.filter((h) => h >= PENCIL_MARK_HEIGHT * digit));
    if (height / CELL < SMALL_DIGIT_HEIGHT) {
      margin = rint((CELL_PX - height / TRAIN_DIGIT_HEIGHT) / 2);
      zoomed = true;
    }
  }
  const cells: Cell[] = [];
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      cells.push(scoped((t) => cleanCell(t, cellAt(t, binary, row, col, margin))));
    }
  }
  return { cells, zoomed };
}

function medianOf(sorted: number[]): number {
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function cellAt(s: Scope, grid: Mat, row: number, col: number, margin: number): Mat {
  const side = CELL_PX - 2 * margin;
  return crop(s, grid, col * CELL_PX + margin, row * CELL_PX + margin, side, side);
}

/** Height of the tallest interior ink blob in each cell that has one. */
function digitHeights(binary: Mat, size: number): number[] {
  const cv = opencv();
  const heights: number[] = [];
  scoped((s) => {
    const ink = s.mat();
    cv.threshold(binary, ink, 127, 255, cv.THRESH_BINARY_INV);
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        scoped((t) => {
          const stats = t.mat();
          const count = cv.connectedComponentsWithStats(cellAt(t, ink, row, col, 1), t.mat(), stats, t.mat());
          let tallest = 0;
          const data = stats.data32S;
          for (let i = 1; i < count; i++) {
            const [x, y, w, h] = data.subarray(i * 5, i * 5 + 4);
            // Skip grid-line fragments, which touch the cell's edge.
            if (x > 0 && y > 0 && x + w < CELL && y + h < CELL) tallest = Math.max(tallest, h);
          }
          if (tallest >= CELL * 0.2) heights.push(tallest);
        });
      }
    }
  });
  return heights;
}

/** A cell as the CNN sees it, and its blankness. */
function cleanCell(s: Scope, cell: Mat): Cell {
  const cv = opencv();
  let gray = cell;
  if (cell.rows !== CELL) {
    gray = s.mat();
    cv.resize(cell, gray, new cv.Size(CELL, CELL));
  }
  const blurred = s.mat();
  cv.GaussianBlur(gray, blurred, new cv.Size(3, 3), 0);
  const enhanced = s.mat();
  s.own(new cv.CLAHE(4, new cv.Size(4, 4))).apply(blurred, enhanced);
  const binary = s.mat();
  cv.threshold(enhanced, binary, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
  const kernel = ones(s, 2, 2);
  const clean = inverted(s, morph(s, morph(s, binary, 'open', kernel), 'dilate', kernel));
  const pixels = clean.data.slice();
  return { clean: pixels, likelyBlank: isLikelyBlank(s, clean), recheck: () => blankRecheck(pixels) };
}

function isLikelyBlank(s: Scope, clean: Mat): boolean {
  const cv = opencv();
  const small = s.mat();
  cv.resize(clean, small, new cv.Size(24, 24));
  const { data } = small;
  const average = mean(data);
  let squares = 0;
  for (const v of data) squares += (v - average) ** 2;
  if (Math.sqrt(squares / data.length) < 4) return true;
  const binary = s.mat();
  cv.threshold(small, binary, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
  return mean(binary.data) / 255 < 0.025;
}

/** A cell the CNN was unsure of, binarized again at a finer scale. */
function blankRecheck(pixels: Uint8Array): Uint8Array {
  const cv = opencv();
  return scoped((s) => {
    const image = s.own(new cv.Mat(CELL, CELL, cv.CV_8UC1));
    image.data.set(pixels);
    const blurred = s.mat();
    cv.GaussianBlur(image, blurred, new cv.Size(3, 3), 0);
    let adaptive = s.mat();
    cv.adaptiveThreshold(blurred, adaptive, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 9, 2);
    if (mean(adaptive.data) < 127) adaptive = inverted(s, adaptive);
    return morph(s, adaptive, 'erode', ones(s, 2, 2)).data.slice();
  });
}

interface Reading {
  value: number;
  confidence: number;
  candidates: [digit: number, prob: number][];
}

async function readCells(
  model: Model, cells: Cell[], size: number, digitThreshold: number,
): Promise<Recognition> {
  const primary = await predict(model, cells.map((cell) => cell.clean));
  const readings = primary.map((probs) => readingOf(probs, digitThreshold));
  const unsure: number[] = [];
  readings.forEach(({ value, confidence }, i) => {
    const sure = value !== 0
      ? confidence >= digitThreshold
      : confidence >= BLANK_THRESHOLD && cells[i].likelyBlank;
    if (!sure) unsure.push(i);
  });
  if (unsure.length) {
    const again = await predict(model, unsure.map((i) => cells[i].recheck()));
    unsure.forEach((i, j) => {
      const reading = readingOf(again[j], digitThreshold);
      const before = readings[i];
      const digit = reading.value !== 0 && reading.confidence >= digitThreshold;
      const blank = before.value === 0 && reading.value === 0 && reading.confidence >= before.confidence;
      if (digit || blank) readings[i] = reading;
    });
  }
  const predictions = readings.map((reading, index) => (
    { index, row: Math.floor(index / size), col: index % size, ...reading }
  ));
  const grid = Array.from({ length: size }, (_, r) => readings.slice(r * size, (r + 1) * size).map(({ value }) => value));
  return { grid, predictions };
}

/** Class probabilities of each cell; class k is the value k, 0 is blank. */
async function predict(model: Model, images: Uint8Array[]): Promise<number[][]> {
  const input = new Float32Array(images.length * CELL * CELL);
  images.forEach((image, i) => {
    for (let k = 0; k < image.length; k++) input[i * CELL * CELL + k] = image[k] / 255;
  });
  const [logits] = await model(input, [images.length, 1, CELL, CELL]);
  const classes = logits.length / images.length;
  return images.map((_, i) => {
    const row = Array.from(logits.subarray(i * classes, (i + 1) * classes));
    const max = Math.max(...row);
    const exp = row.map((x) => Math.exp(x - max));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((x) => Math.fround(x / total));
  });
}

function readingOf(probs: number[], digitThreshold: number): Reading {
  const candidates = probs
    .map((prob, digit): [number, number] => [digit, prob])
    .filter(([digit]) => digit !== 0)
    .sort((a, b) => b[1] - a[1] || b[0] - a[0])
    .slice(0, TOP_CANDIDATES);
  const best = probs.indexOf(Math.max(...probs));
  // An unknown digit is not a given; keep the actual blank probability.
  const value = best !== 0 && probs[best] < digitThreshold ? 0 : best;
  return { value, confidence: probs[value], candidates };
}

function mean(data: Uint8Array): number {
  let total = 0;
  for (const v of data) total += v;
  return total / data.length;
}
