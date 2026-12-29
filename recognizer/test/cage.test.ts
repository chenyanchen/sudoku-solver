import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { rulesShown, type CageReading } from '../src/cage.ts';
import { answer, boxesOf, CLASSIC, isRules, type Grid } from '../src/solver.ts';

interface Label { givens: string[]; cages?: { sum: number; cells: number[] }[]; regions?: string[] }
const labels: Record<string, Label> = Object.assign({}, ...['labels', 'dev_labels'].map((name) =>
  JSON.parse(readFileSync(new URL(`../../data/variants/${name}.json`, import.meta.url), 'utf8'))));

/** What the Cage CNN should see of these cages and regions (scripts/eval_cage_cnn.py: truth). */
function seen(size: number, cages: { sum: number; cells: number[] }[] = [], regions = boxesOf(size)): CageReading {
  const cageOf = new Array<number>(size * size).fill(-1);
  const sums = new Array<number>(size * size).fill(0);
  cages.forEach(({ sum, cells }, k) => {
    for (const cell of cells) cageOf[cell] = k;
    sums[Math.min(...cells)] = sum;
  });
  const lines = (area: (number | string)[]) => ({
    right: area.map((k, cell) => cell % size === size - 1 || k !== area[cell + 1]),
    below: area.map((k, cell) => cell >= size * (size - 1) || k !== area[cell + size]),
  });
  return { size, cages: lines(cageOf), regions: lines(regions.flat()), sums };
}

test('the lines and sums of the real variants make their rules, and those one solution', () => {
  for (const [name, { givens, cages, regions }] of Object.entries(labels)) {
    const rules = rulesShown(seen(9, cages, regions?.map((row) => [...row].map(Number)) as Grid | undefined));
    assert.ok(rules && isRules(rules, 9), name);
    const shown = (rules.cages ?? []).map(({ cells, sum }) => ({ sum, cells: cells.map(([r, c]) => 9 * r + c) }));
    const sorted = (list: { sum: number; cells: number[] }[]) =>
      list.map(({ sum, cells }) => ({ sum, cells: [...cells].sort((a, b) => a - b) })).sort((a, b) => a.cells[0] - b.cells[0]);
    assert.deepEqual(shown, sorted(cages ?? []), name);
    assert.equal(Boolean(rules.regions), Boolean(regions), name);
    assert.equal(answer(givens.map((row) => [...row].map((c) => Number(c) || 0)), rules).status, 'unique', name);
  }
});

test('a grid without cages and with the usual boxes, or none, is a classic one', () => {
  for (const size of [6, 9]) {
    assert.equal(rulesShown(seen(size)), CLASSIC);
    assert.equal(rulesShown(seen(size, [], Array.from({ length: size }, () => Array(size).fill(0)))), CLASSIC);
  }
});

test('lines and sums that do not fit together make no rules', () => {
  const open = seen(9, [{ sum: 10, cells: [0, 1, 9, 10] }]);
  open.cages.right[0] = true; // a line that ends inside the cage
  assert.equal(rulesShown(open), null);
  const twice = seen(9, [{ sum: 10, cells: [0, 1, 9] }]);
  twice.sums[9] = 4;
  assert.equal(rulesShown(twice), null);
  const uneven = seen(9, [], labels['3e5d4bfc'].regions!.map((row) => [...row].map(Number)));
  uneven.regions.right[uneven.regions.right.indexOf(true)] = false; // two regions run together
  assert.equal(rulesShown(uneven), null);
});

test('a few stray lines and sums are no variant', () => {
  const noisy = seen(9);
  noisy.regions.right[2] = false; // two boxes run together
  for (const cell of [41, 42, 43]) noisy.regions.below[cell] = true;
  noisy.cages.right[64] = true; // a line that encloses nothing
  noisy.sums[30] = 14; // a pencil mark, say
  assert.equal(rulesShown(noisy), CLASSIC);
});

test('a sum that no digits reach is pointed out; rules from outside are checked', () => {
  const blank = Array.from({ length: 9 }, () => Array<number>(9).fill(0));
  const cage = { cells: [[0, 0], [0, 1]] as [number, number][], sum: 18 };
  assert.deepEqual(answer(blank, { cages: [cage] }), {
    success: false, original: blank, solved: null, status: 'unsolvable', conflicts: [], doubtful: [0],
  });
  assert.ok(isRules({ cages: [cage] }, 9) && isRules({}, 9) && isRules({ regions: boxesOf(6) }, 6));
  for (const wrong of [null, { cages: [cage, cage] }, { cages: [{ ...cage, sum: 46 }] }, { cages: [{ ...cage, cells: [[0, 9]] }] },
    { cages: [{ ...cage, cells: [] }] }, { regions: boxesOf(6) }, { regions: blank }]) {
    assert.ok(!isRules(wrong, 9), JSON.stringify(wrong));
  }
});
