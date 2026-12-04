import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decode, type CellPrediction } from '../src/decode.ts';
import { isValidPlacement, search, solve, solveUnique, undeterminedCells, type Grid } from '../src/solver.ts';

// The puzzles and cases of tests/test_pipeline.py and tests/test_solver.py.
const PUZZLE: Grid = [
  [6, 0, 8, 0, 0, 3, 0, 2, 4],
  [4, 3, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 5, 0, 0, 8, 0],
  [8, 6, 0, 4, 7, 0, 0, 3, 0],
  [0, 7, 4, 1, 6, 2, 8, 9, 5],
  [1, 0, 0, 5, 0, 0, 0, 0, 7],
  [2, 0, 6, 0, 4, 0, 1, 0, 0],
  [0, 4, 3, 8, 0, 0, 6, 0, 0],
  [0, 8, 0, 7, 2, 6, 9, 0, 0],
];

function predictions(grid: Grid): CellPrediction[] {
  return grid.flat().map((value, index) => ({
    index, row: Math.floor(index / 9), col: index % 9, value, confidence: 0.99, candidates: [[value || 1, 0.01]],
  }));
}

function replaced(grid: Grid, row: number, col: number, value: number): Grid {
  const out = grid.map((r) => r.slice());
  out[row][col] = value;
  return out;
}

test('a unique puzzle is solved without edits', () => {
  const result = decode(PUZZLE, predictions(PUZZLE));
  assert.equal(result.status, 'unique');
  assert.deepEqual(result.solution, solve(PUZZLE));
  assert.deepEqual(result.corrections, []);
});

test('a conflicting misread is replaced by a candidate', () => {
  const grid = replaced(PUZZLE, 0, 0, 8); // conflicts with r1c3
  const read = predictions(grid);
  Object.assign(read[0], { confidence: 0.35, candidates: [[8, 0.35], [6, 0.3]] });
  const result = decode(grid, read);
  assert.deepEqual(result.grid, PUZZLE);
  assert.deepEqual(result.corrections, [{ row: 0, col: 0, from: 8, to: 6 }]);
});

test('a missed given is restored from a blank cell\'s candidate', () => {
  const index = PUZZLE.flat().findIndex((value, i) =>
    value && solveUnique(replaced(PUZZLE, Math.floor(i / 9), i % 9, 0)).count > 1);
  const [row, col] = [Math.floor(index / 9), index % 9];
  const grid = replaced(PUZZLE, row, col, 0);
  const read = predictions(grid);
  read[index].candidates = [[PUZZLE[row][col], 0.4]];
  assert.deepEqual(decode(grid, read).grid, PUZZLE);
});

test('unrepairable grids report why', () => {
  const sparse: Grid = Array.from({ length: 9 }, () => Array(9).fill(0));
  sparse[0][0] = 5;
  assert.equal(decode(sparse, predictions(sparse)).status, 'ambiguous');
  const broken = replaced(PUZZLE, 0, 0, 7);
  const result = decode(broken, predictions(broken));
  assert.equal(result.status, 'unsolvable');
  assert.equal(result.solution, null);
});

test('competing corrections are not trusted', () => {
  const truth: Grid = [
    [0, 0, 0, 9, 0, 2, 3, 0, 7],
    [4, 9, 0, 0, 0, 0, 0, 0, 2],
    [0, 0, 7, 0, 8, 4, 0, 0, 0],
    [0, 5, 0, 6, 2, 0, 0, 0, 0],
    [3, 0, 0, 0, 0, 0, 2, 7, 0],
    [6, 2, 0, 0, 4, 0, 0, 0, 1],
    [1, 0, 8, 0, 5, 0, 0, 6, 0],
    [0, 0, 6, 4, 0, 1, 5, 0, 0],
    [0, 7, 2, 0, 0, 6, 0, 9, 0],
  ];
  const grid = replaced(replaced(truth, 5, 8, 9), 7, 5, 9);
  const read = predictions(grid);
  const doubts: [number, number, [number, number][]][] = [
    [5, 8, [[9, 0.29], [1, 0.19], [2, 0.18], [6, 0.16]]],
    [6, 0, [[1, 0.27], [9, 0.26], [6, 0.2], [2, 0.09]]],
    [7, 5, [[9, 0.32], [6, 0.21], [1, 0.19], [2, 0.13]]],
  ];
  for (const [row, col, candidates] of doubts) {
    Object.assign(read[row * 9 + col], { confidence: candidates[0][1], candidates });
  }
  assert.equal(decode(grid, read).status, 'unsolvable');
});

test('inked blanks are filled beyond the edit budget', () => {
  const grid = PUZZLE.map((row) => row.slice());
  const read = predictions(grid);
  for (const index of [0, 2, 8, 9]) {
    const { row, col } = read[index];
    Object.assign(read[index], { value: 0, confidence: 0.01, candidates: [[PUZZLE[row][col], 0.5]] });
    grid[row][col] = 0;
  }
  assert.deepEqual(decode(grid, read).grid, PUZZLE);
});

test('undetermined cells are those that differ between solutions', () => {
  const solution = solve(PUZZLE)!;
  // Two rows of one band, two columns: swapping 1s and 2s gives both solutions.
  const open = solution.map((row) => row.map((value) => (value <= 2 ? 0 : value)));
  const found = solve(open)!;
  const cells = undeterminedCells(open, found)!;
  assert.ok(cells.length > 0);
  assert.ok(cells.every(([r, c]) => open[r][c] === 0));
  assert.deepEqual(undeterminedCells(PUZZLE, solution), []);
});

test('16x16 boxes are 4x4', () => {
  const size = 16;
  const full: Grid = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => ((4 * (r % 4) + Math.floor(r / 4) + c) % size) + 1));
  assert.ok(full.every((row, r) => row.every((value, c) => isValidPlacement(full, r, c, value))));
  const holes = full.map((row, r) => row.map((value, c) => ((r * 7 + c * 3) % 5 === 0 ? 0 : value)));
  assert.deepEqual(solve(holes), full);
});

test('an exhausted budget is not a unique solution', () => {
  const empty: Grid = Array.from({ length: 9 }, () => Array(9).fill(0));
  assert.equal(search(empty, 2, 10).exhausted, true);
  assert.deepEqual(solveUnique(empty, 10), { solution: null, count: 2 });
});
