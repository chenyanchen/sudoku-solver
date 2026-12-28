import assert from 'node:assert/strict';
import { test } from 'node:test';
import { rint } from '../src/numeric.ts';
import { fillInkedBlanks, type CellPrediction } from '../src/digits.ts';

test('rint rounds half to even', () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, -1.5, 1.2, -1.7].map((x) => rint(x) + 0), [0, 2, 2, 0, -2, 1, -2]);
});

test('a cell that is surely not blank gets its top candidate', () => {
  const cell = (index: number, confidence: number): CellPrediction => (
    { index, row: 0, col: index, value: 0, confidence, candidates: [[7, 0.4], [1, 0.3]] }
  );
  const { grid, predictions } = fillInkedBlanks({ grid: [[0, 0]], predictions: [cell(0, 0.01), cell(1, 0.44)] });
  assert.deepEqual(grid, [[7, 0]]);
  assert.deepEqual(predictions.map(({ value, confidence }) => [value, confidence]), [[7, 0.4], [0, 0.44]]);
});
