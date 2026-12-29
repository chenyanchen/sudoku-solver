import assert from 'node:assert/strict';
import { test } from 'node:test';
import { conflicts, isGrid, isValidPlacement, search, solve, solveUnique, statusOf, undeterminedCells, type Grid } from '../src/solver.ts';

// The puzzles and cases of tests/test_solver.py.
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

function replaced(grid: Grid, row: number, col: number, value: number): Grid {
  const out = grid.map((r) => r.slice());
  out[row][col] = value;
  return out;
}

test('the solver says what it thinks of givens', () => {
  assert.equal(statusOf(PUZZLE), 'unique');
  const sparse: Grid = Array.from({ length: 9 }, () => Array(9).fill(0));
  sparse[0][0] = 5;
  assert.equal(statusOf(sparse), 'ambiguous');
  assert.equal(statusOf(replaced(PUZZLE, 0, 0, 7)), 'unsolvable');
});

test('conflicts are the givens to check', () => {
  assert.deepEqual(conflicts(PUZZLE), []);
  assert.deepEqual(conflicts(replaced(PUZZLE, 0, 0, 8)), [[0, 0], [0, 2], [3, 0]]); // row and box, column
  assert.deepEqual(conflicts(replaced(PUZZLE, 0, 0, 7)), []); // no solution, but no repeat either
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

test('6x6 boxes are two rows by three columns', () => {
  const puzzle: Grid = [[1, 5, 0, 0, 0, 3], [0, 3, 0, 0, 2, 0], [0, 6, 0, 0, 1, 0], [3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 1], [0, 0, 3, 2, 0, 0]];
  const solution: Grid = [[1, 5, 2, 4, 6, 3], [4, 3, 6, 1, 2, 5], [5, 6, 4, 3, 1, 2], [3, 2, 1, 5, 4, 6], [2, 4, 5, 6, 3, 1], [6, 1, 3, 2, 5, 4]];
  assert.ok(isGrid(puzzle));
  assert.deepEqual(solveUnique(puzzle), { solution, count: 1 });
  assert.deepEqual(conflicts(replaced(puzzle, 1, 0, 5)), [[0, 1], [1, 0]]); // a box, neither row nor column
  assert.ok(!isGrid(replaced(puzzle, 5, 5, 7)));
});

test('an exhausted budget is not a unique solution', () => {
  const empty: Grid = Array.from({ length: 9 }, () => Array(9).fill(0));
  assert.equal(search(empty, 2, 10).exhausted, true);
  assert.deepEqual(solveUnique(empty, 10), { solution: null, count: 2 });
});
