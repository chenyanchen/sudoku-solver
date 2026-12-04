import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fitLines } from '../src/lattice.ts';
import { rint, sum } from '../src/numeric.ts';

test('rint rounds half to even', () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, -1.5, 1.2, -1.7].map((x) => rint(x) + 0), [0, 2, 2, 0, -2, 1, -2]);
});

test('sum adds as numpy does', () => {
  const values = Array.from({ length: 17 }, (_, i) => 0.1 * (i + 1));
  const r = values.slice(0, 8).map((value, k) => value + values[8 + k]);
  assert.equal(sum(values), r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7])) + values[16]);
});

// tests/test_recognizer.py checks that Python still gives these results.
test('lines fit as in Python', () => {
  const cases = JSON.parse(readFileSync(new URL('fit_lines.json', import.meta.url), 'utf8'));
  for (const { peaks, spacing, count, min_hits, prior, seen, phase, result } of cases) {
    const at = phase && { position: phase[0], period: phase[1], pinned: phase[2] };
    const found = fitLines(peaks, spacing, count, min_hits, prior, seen, at);
    if (result === null) assert.equal(found, null);
    else result.forEach((value: number, i: number) => assert.ok(Math.abs(found![i] - value) < 1e-9));
  }
});
