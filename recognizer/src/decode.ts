// Port of decode() in backend/ocr/pipeline.py.

import { isValidPlacement, solveUnique, type Grid } from './solver.ts';

export type Status = 'unique' | 'ambiguous' | 'unsolvable';

export interface CellPrediction {
  index: number;
  row: number;
  col: number;
  value: number;
  confidence: number;
  candidates: [digit: number, prob: number][];
}

export interface Correction {
  row: number;
  col: number;
  from: number;
  to: number;
}

export interface Recognition {
  grid: Grid; // givens after correction
  solution: Grid | null; // set only when the givens have exactly one solution
  status: Status;
  corrections: Correction[];
  predictions: CellPrediction[];
}

export const MIN_PUZZLE_GIVENS = 17; // no 9x9 puzzle with fewer has a unique solution
// Below this blank probability a cell read as blank holds a digit in a font
// the CNN is unsure of; across the labeled grids every such cell was a digit.
const INKED_BLANK_PROB = 0.05;
const MAX_CHANGES = 2;
const MAX_CELLS = 10;
const MIN_PROB = 0.15;

export const givens = (grid: Grid): number => grid.flat().filter((value) => value !== 0).length;

/** The most plausible correction of `raw` that has a unique solution: fewest
 * edits first, trusted only when no other with as few edits leads to a
 * different solution. */
export function decode(raw: Grid, rawPredictions: CellPrediction[]): Recognition {
  const { grid, predictions } = fillInkedBlanks(raw, rawPredictions);
  const first = solveUnique(grid);
  if (first.count === 1) return { grid, solution: first.solution, status: 'unique', corrections: [], predictions };

  // Ambiguous → a given was missed; unsolvable → a given was misread.
  const fillBlanks = first.count > 1;
  const failed = (): Recognition => ({
    grid, solution: null, status: fillBlanks ? 'ambiguous' : 'unsolvable', corrections: [], predictions,
  });
  const size = grid.length;
  if (fillBlanks && size === 9 && givens(grid) + MAX_CHANGES < MIN_PUZZLE_GIVENS) return failed();

  const options = editOptions(grid, predictions, fillBlanks);
  const doubtful = [...options.keys()].sort((a, b) => options.get(b)!.doubt - options.get(a)!.doubt).slice(0, MAX_CELLS);

  let best: Recognition | null = null;
  for (let k = 1; k <= MAX_CHANGES; k++) {
    for (const cells of combinations(doubtful, k)) {
      for (const values of product(cells.map((idx) => options.get(idx)!.values))) {
        const candidate = grid.map((row) => row.slice());
        cells.forEach((idx, i) => { candidate[Math.floor(idx / size)][idx % size] = values[i]; });
        if (!cells.every((idx, i) => isValidPlacement(candidate, Math.floor(idx / size), idx % size, values[i]))) continue;
        const { solution, count } = solveUnique(candidate);
        if (count !== 1) continue;
        if (best) {
          if (JSON.stringify(solution) !== JSON.stringify(best.solution)) return failed();
          continue;
        }
        const corrections = cells.map((idx, i) => {
          const row = Math.floor(idx / size);
          const col = idx % size;
          return { row, col, from: grid[row][col], to: values[i] };
        });
        best = { grid: candidate, solution, status: 'unique', corrections, predictions };
      }
    }
    if (best) return best;
  }
  return failed();
}

/** Give blank-read cells with ink their top candidate, at its confidence. */
function fillInkedBlanks(raw: Grid, rawPredictions: CellPrediction[]): { grid: Grid; predictions: CellPrediction[] } {
  const grid = raw.map((row) => row.slice());
  const predictions = rawPredictions.map((pred) => {
    if (pred.value !== 0 || pred.confidence >= INKED_BLANK_PROB || !pred.candidates.length) return pred;
    const [value, confidence] = pred.candidates[0];
    grid[pred.row][pred.col] = value;
    return { ...pred, value, confidence };
  });
  return { grid, predictions };
}

/** Alternative values and doubt of the cells worth editing, by cell index. */
function editOptions(
  grid: Grid, predictions: CellPrediction[], fillBlanks: boolean,
): Map<number, { doubt: number; values: number[] }> {
  const options = new Map<number, { doubt: number; values: number[] }>();
  for (const pred of predictions) {
    const value = grid[pred.row][pred.col];
    const digits = pred.candidates.filter(([d, p]) => p >= MIN_PROB && d !== value).map(([d]) => d);
    if (fillBlanks && value === 0 && digits.length) {
      options.set(pred.index, { doubt: pred.candidates[0][1], values: digits });
    } else if (!fillBlanks && value !== 0) {
      const conflict = !isValidPlacement(grid, pred.row, pred.col, value);
      options.set(pred.index, { doubt: conflict ? 2 : 1 - pred.confidence, values: [...digits, 0] });
    }
  }
  return options;
}

function* combinations<T>(items: T[], k: number, from = 0): Generator<T[]> {
  if (k === 0) {
    yield [];
    return;
  }
  for (let i = from; i <= items.length - k; i++) {
    for (const rest of combinations(items, k - 1, i + 1)) yield [items[i], ...rest];
  }
}

function* product<T>(lists: T[][]): Generator<T[]> {
  if (!lists.length) {
    yield [];
    return;
  }
  for (const head of lists[0]) for (const tail of product(lists.slice(1))) yield [head, ...tail];
}
