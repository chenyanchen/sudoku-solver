// Port of backend/solver/backtracking.py: bitmask backtracking with MRV.

export type Grid = number[][];

const MAX_NODES = 100_000;

/** Rows and columns of a box, by the size of the grid. */
const BOXES: Record<number, readonly [rows: number, cols: number]> = { 6: [2, 3], 9: [3, 3], 16: [4, 4] };

/** Is a grid of this size read and solved? */
export const isSize = (size: number): boolean => size in BOXES;

/** Cells of a killer that hold different digits adding up to `total`. */
export interface Cage {
  cells: [row: number, col: number][];
  total: number;
}

/** What a puzzle's rules add to rows and columns: a killer's cages, a jigsaw's regions. */
export interface Rules {
  cages?: Cage[];
  /** The region of each cell, from 0; boxes if there are none. */
  regions?: Grid | null;
}

export const CLASSIC: Rules = {};

export const boxesOf = (size: number): Grid => {
  const [boxRows, boxCols] = BOXES[size]; // as many boxes side by side as a box has rows
  return Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) =>
    Math.floor(r / boxRows) * boxRows + Math.floor(c / boxCols)));
};

const optionsBySizeCellsTotal = new Map<string, number[]>();

/** The sets of `cells` different digits up to `size` that add up to `total`, as bitmasks. */
function cageOptions(size: number, cells: number, total: number): number[] {
  const key = `${size} ${cells} ${total}`;
  let options = optionsBySizeCellsTotal.get(key);
  if (!options) {
    const found: number[] = [];
    const add = (from: number, left: number, rest: number, mask: number): void => {
      if (!left) {
        if (!rest) found.push(mask);
        return;
      }
      for (let digit = from; digit <= size && digit <= rest; digit++) add(digit + 1, left - 1, rest - digit, mask | (1 << digit));
    };
    add(1, cells, total, 0);
    optionsBySizeCellsTotal.set(key, options = found);
  }
  return options;
}

export interface Search {
  found: Grid[];
  exhausted: boolean;
  nodes: number;
}

/** The solution if it is the only one, and the solution count capped at 2
 * (an exhausted node budget counts as a second solution). */
export function solveUnique(grid: Grid, rules = CLASSIC, maxNodes = MAX_NODES): { solution: Grid | null; count: number } {
  const { found, exhausted } = search(grid, 2, maxNodes, rules);
  const count = exhausted ? 2 : found.length;
  return { solution: count === 1 ? found[0] : null, count };
}

export type Status = 'unique' | 'ambiguous' | 'unsolvable';

/** What the solver says about givens; it never changes them, nor the rules read with them. */
export const statusOf = (grid: Grid, rules = CLASSIC): Status =>
  (['unsolvable', 'unique', 'ambiguous'] as const)[solveUnique(grid, rules).count];

/** Cells whose value is in their row, column, region or cage twice: the ones to check. */
export function conflicts(grid: Grid, rules = CLASSIC): [number, number][] {
  return grid.flatMap((row, r) => row.flatMap((value, c): [number, number][] =>
    (value && !isValidPlacement(grid, r, c, value, rules) ? [[r, c]] : [])));
}

/** Cages whose total no digits reach beside their givens: a misread total, or a given to check. */
export function doubtfulCages(grid: Grid, cages: Cage[]): number[] {
  return cages.flatMap(({ cells, total }, k) => {
    const given = cells.reduce((mask, [r, c]) => (grid[r][c] ? mask | (1 << grid[r][c]) : mask), 0);
    return cageOptions(grid.length, cells.length, total).some((option) => (option & given) === given) ? [] : [k];
  });
}

/** The first solution found, or null. */
export function solve(grid: Grid, rules = CLASSIC, maxNodes = MAX_NODES): Grid | null {
  return search(grid, 1, maxNodes, rules).found[0] ?? null;
}

/** Empty cells whose value differs between solutions; null if the node budget
 * (over all searches) runs out before every cell is settled. */
export function undeterminedCells(
  grid: Grid, solution: Grid, rules = CLASSIC, maxNodes = 200_000,
): [number, number][] | null {
  const size = grid.length;
  const marked = new Set<number>();
  let budget = maxNodes;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (grid[r][c] || marked.has(r * size + c)) continue;
      for (let value = 1; value <= size; value++) {
        if (value === solution[r][c] || !isValidPlacement(grid, r, c, value, rules)) continue;
        const trial = grid.map((row) => row.slice());
        trial[r][c] = value;
        const { found, exhausted, nodes } = search(trial, 1, budget, rules);
        budget -= nodes;
        if (exhausted) return null;
        if (found.length) {
          for (let i = 0; i < size; i++) {
            for (let j = 0; j < size; j++) if (found[0][i][j] !== solution[i][j]) marked.add(i * size + j);
          }
          break;
        }
      }
    }
  }
  return [...marked].sort((a, b) => a - b).map((k) => [Math.floor(k / size), k % size]);
}

/** What the solver has to say about a puzzle. */
export interface Answer {
  success: boolean;
  original: Grid;
  solved: Grid | null;
  status: Status;
  /** When unsolvable: givens that repeat, and cages (by their place in `rules.cages`) whose totals no digits reach. */
  conflicts?: [number, number][];
  doubtful?: number[];
  /** When ambiguous: the cells that differ between solutions, null if that could not be settled in time. */
  undetermined?: [number, number][] | null;
}

export function answer(grid: Grid, rules = CLASSIC): Answer {
  const unsolved = (repeated: [number, number][], doubtful: number[]): Answer =>
    ({ success: false, original: grid, solved: null, status: 'unsolvable', conflicts: repeated, doubtful });
  const repeated = conflicts(grid, rules);
  const doubtful = doubtfulCages(grid, rules.cages ?? []);
  if (repeated.length || doubtful.length) return unsolved(repeated, doubtful);
  const { solution: unique, count } = solveUnique(grid, rules);
  const solved = unique ?? solve(grid, rules);
  if (!solved) return unsolved([], []);
  const undetermined = count > 1 ? undeterminedCells(grid, solved, rules) : [];
  if (undetermined === null || undetermined.length) {
    return { success: true, original: grid, solved, status: 'ambiguous', undetermined };
  }
  return { success: true, original: grid, solved, status: 'unique' };
}

/** Are these rules for a grid of `size`? For what comes from outside. */
export function isRules(value: unknown, size: number): value is Rules {
  if (typeof value !== 'object' || value === null) return false;
  const { cages = [], regions = null } = value as Rules;
  const within = (n: unknown, from: number, to: number) => Number.isInteger(n) && (n as number) >= from && (n as number) <= to;
  if (!Array.isArray(cages) || !cages.every((cage) => Array.isArray(cage?.cells) && within(cage.cells.length, 1, size)
    && within(cage.total, 1, (size * (size + 1)) / 2)
    && cage.cells.every((cell: unknown) => Array.isArray(cell) && cell.length === 2 && cell.every((n) => within(n, 0, size - 1))))) return false;
  const inCages = cages.flatMap((cage) => cage.cells.map(([r, c]) => r * size + c));
  if (new Set(inCages).size !== inCages.length) return false;
  if (regions === null) return true;
  if (!Array.isArray(regions) || regions.length !== size || !regions.every((row) => Array.isArray(row) && row.length === size)) return false;
  const cells = regions.flat();
  return cells.every((k) => within(k, 0, size - 1)) && Array.from({ length: size }, (_, k) => cells.filter((x) => x === k).length).every((n) => n === size);
}

function bitCount(x: number): number {
  let n = 0;
  for (; x; x &= x - 1) n++;
  return n;
}

const BUDGET_EXHAUSTED = Symbol('budget exhausted');

/** Find up to `limit` solutions. */
export function search(grid: Grid, limit: number, maxNodes: number, { cages = [], regions }: Rules = CLASSIC): Search {
  const size = grid.length;
  const regionOf = regions ?? boxesOf(size);
  const allValues = ((1 << size) - 1) << 1; // bits 1..size
  const rows = new Int32Array(size);
  const cols = new Int32Array(size);
  const boxes = new Int32Array(size);
  const used = [rows, cols, boxes];
  // Cells in no cage share the last one, which takes any digits.
  const free = cages.length;
  const cageOf = grid.map((row) => row.map(() => free));
  cages.forEach((cage, k) => cage.cells.forEach(([r, c]) => { cageOf[r][c] = k; }));
  const options = cages.map((cage) => cageOptions(size, cage.cells.length, cage.total));
  const inCage = new Int32Array(free + 1); // digits in each cage
  const reachable = cages.map(() => new Map<number, number>()); // by the digits in it, those that can join them
  const empties: [number, number, number, number][] = [];
  const cells = grid.map((row) => row.slice());
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const b = regionOf[r][c];
      const k = cageOf[r][c];
      const value = cells[r][c];
      if (value === 0) {
        empties.push([r, c, b, k]);
        continue;
      }
      const bit = 1 << value;
      if ((rows[r] | cols[c] | boxes[b]) & bit || (k !== free && inCage[k] & bit)) return { found: [], exhausted: false, nodes: 0 };
      rows[r] |= bit;
      cols[c] |= bit;
      boxes[b] |= bit;
      inCage[k] |= bit;
    }
  }
  const reaches = (choices: number[], k: number): boolean => choices.some((option) => (option & inCage[k]) === inCage[k]);
  if (!options.every(reaches)) return { found: [], exhausted: false, nodes: 0 };

  const found: Grid[] = [];
  let nodes = 0;

  /** The digits that can join those in cage k on the way to its total. */
  function joining(k: number): number {
    const inside = inCage[k];
    let mask = reachable[k].get(inside);
    if (mask === undefined) {
      mask = 0;
      for (const option of options[k]) if ((option & inside) === inside) mask |= option;
      mask &= ~inside;
      reachable[k].set(inside, mask);
    }
    return mask;
  }

  /** A digit with one place left in a unit, or null; false if it has none. */
  function hiddenSingle(masks: number[]): { i: number; bit: number } | null | false {
    for (let unit = 0; unit < 3; unit++) {
      const groups = new Map<number, number[]>();
      empties.forEach((cell, i) => {
        const members = groups.get(cell[unit]);
        if (members) members.push(i);
        else groups.set(cell[unit], [i]);
      });
      for (const [u, members] of groups) {
        let missing = allValues & ~used[unit][u];
        while (missing) {
          const bit = missing & -missing;
          missing ^= bit;
          let places = 0;
          let place = -1;
          for (const i of members) {
            if (masks[i] & bit) {
              if (places++ === 0) place = i;
              else break;
            }
          }
          if (places === 0) return false;
          if (places === 1) return { i: place, bit };
        }
      }
    }
    return null;
  }

  function recurse(): boolean {
    if (++nodes > maxNodes) throw BUDGET_EXHAUSTED;
    if (!empties.length) {
      found.push(cells.map((row) => row.slice()));
      return found.length >= limit;
    }
    // Branch on the most constrained choice: a cell with the fewest
    // candidates (MRV), or a digit with only one place left in a unit.
    let bestI = 0;
    let bestMask = 0;
    let bestN = size + 1;
    const masks: number[] = [];
    for (let i = 0; i < empties.length; i++) {
      const [r, c, b, k] = empties[i];
      let mask = allValues & ~(rows[r] | cols[c] | boxes[b]);
      if (k !== free) mask &= joining(k);
      masks.push(mask);
      const n = bitCount(mask);
      if (n < bestN) {
        bestI = i;
        bestMask = mask;
        bestN = n;
        if (n <= 1) break;
      }
    }
    if (bestN === 0) return false;
    if (bestN > 1) {
      const single = hiddenSingle(masks);
      if (single === false) return false;
      if (single) {
        bestI = single.i;
        bestMask = single.bit;
      }
    }

    const cell = empties[bestI];
    const [r, c, b, k] = cell;
    const before = inCage[k];
    empties[bestI] = empties[empties.length - 1];
    empties.pop();
    let mask = bestMask;
    let done = false;
    while (mask && !done) {
      const bit = mask & -mask;
      mask ^= bit;
      rows[r] |= bit;
      cols[c] |= bit;
      boxes[b] |= bit;
      inCage[k] = before | bit;
      cells[r][c] = 31 - Math.clz32(bit);
      done = recurse();
      rows[r] ^= bit;
      cols[c] ^= bit;
      boxes[b] ^= bit;
      inCage[k] = before;
    }
    cells[r][c] = 0;
    empties.push(cell);
    const last = empties.length - 1;
    [empties[bestI], empties[last]] = [empties[last], empties[bestI]];
    return done;
  }

  try {
    recurse();
  } catch (error) {
    if (error !== BUDGET_EXHAUSTED) throw error;
    return { found, exhausted: true, nodes };
  }
  return { found, exhausted: false, nodes };
}

/** Whether `value` at (row, col) conflicts with no other cell; true for 0. */
export function isValidPlacement(
  grid: Grid, row: number, col: number, value: number, { cages = [], regions }: Rules = CLASSIC,
): boolean {
  if (value === 0) return true;
  const n = grid.length;
  for (let k = 0; k < n; k++) {
    if (k !== col && grid[row][k] === value) return false;
    if (k !== row && grid[k][col] === value) return false;
  }
  const regionOf = regions ?? boxesOf(n);
  const twice = ([r, c]: [number, number]): boolean => (r !== row || c !== col) && grid[r][c] === value;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) if (regionOf[r][c] === regionOf[row][col] && twice([r, c])) return false;
  }
  return !cages.some(({ cells }) => cells.some(([r, c]) => r === row && c === col) && cells.some(twice));
}

/** Is this a 6x6, 9x9 or 16x16 grid of 0..size? */
export function isGrid(grid: unknown): grid is Grid {
  if (!Array.isArray(grid)) return false;
  const n = grid.length;
  return isSize(n) && grid.every((row) => Array.isArray(row) && row.length === n
    && row.every((cell) => Number.isInteger(cell) && cell >= 0 && cell <= n));
}
