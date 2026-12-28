import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Mat } from '../src/cv.ts';
import { rint } from '../src/numeric.ts';
import { cellPixels, readDigits } from '../src/digits.ts';

test('rint rounds half to even', () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, -1.5, 1.2, -1.7].map((x) => rint(x) + 0), [0, 2, 2, 0, -2, 1, -2]);
});

/** A 9x9 grid whose pixels are [row of the cell, column of the cell, 255 on its trimmed edge]. */
function numbered(): Uint8Array {
  const side = 450;
  const grid = new Uint8Array(side * side * 3);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const edge = y % 50 === 0 || y % 50 === 49 || x % 50 === 0 || x % 50 === 49;
      grid.set([Math.floor(y / 50), Math.floor(x / 50), edge ? 255 : 0], (y * side + x) * 3);
    }
  }
  return grid;
}

test('cells are cut row by row without their edges', () => {
  const cells = cellPixels(numbered(), 9);
  const bytes = 48 * 48 * 3;
  assert.equal(cells.length, 81 * bytes);
  for (const [index, row, col] of [[0, 0, 0], [13, 1, 4], [80, 8, 8]]) {
    const cell = cells.subarray(index * bytes, (index + 1) * bytes);
    assert.ok(cell.every((value, i) => value === [row, col, 0][i % 3]), `cell ${index}`);
  }
});

test('a cell reads as its most likely value', async () => {
  const logits = new Float32Array(81 * 10);
  for (let i = 0; i < 81; i++) logits[i * 10] = 5; // blank
  logits.set([1, 0, 0, 0, 0, 0, 0, 2, 0, 0], 13 * 10); // a doubtful 7 in r2c5
  const { grid, predictions } = await readDigits(async (cells, dims) => {
    assert.deepEqual(dims, [81, 48, 48, 3]);
    assert.ok(cells instanceof Uint8Array);
    return [logits];
  }, { data: numbered() } as unknown as Mat);
  assert.equal(grid.flat().filter(Boolean).length, 1);
  assert.equal(grid[1][4], 7);
  assert.ok(Math.abs(predictions[13].confidence - Math.exp(2) / (Math.exp(2) + Math.exp(1) + 8)) < 1e-6);
});

test('a 9x9 grid holds no letters', async () => {
  const logits = new Float32Array(81 * 17);
  for (let i = 0; i < 81; i++) logits.set([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 3], i * 17); // a B more likely than an 8
  const { grid } = await readDigits(async () => [logits], { data: numbered() } as unknown as Mat);
  assert.ok(grid.flat().every((value) => value === 8));
});
