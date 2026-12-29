// Port of backend/solver/backtracking.py: bitmask backtracking with MRV.

export type Grid = number[][];

const MAX_NODES = 100_000;

/** Rows and columns of a box, by the size of the grid. */
const BOXES: Record<number, readonly [rows: number, cols: number]> = { 6: [2, 3], 9: [3, 3], 16: [4, 4] };

/** Is a grid of this size read and solved? */
export const isSize = (size: number): boolean => size in BOXES;

export interface Search {
  found: Grid[];
  exhausted: boolean;
  nodes: number;
}

/** The solution if it is the only one, and the solution count capped at 2
 * (an exhausted node budget counts as a second solution). */
export function solveUnique(grid: Grid, maxNodes = MAX_NODES): { solution: Grid | null; count: number } {
  const { found, exhausted } = search(grid, 2, maxNodes);
  const count = exhausted ? 2 : found.length;
  return { solution: count === 1 ? found[0] : null, count };
}

export type Status = 'unique' | 'ambiguous' | 'unsolvable';

/** What the solver says about givens; it never changes them. */
export const statusOf = (grid: Grid): Status =>
  (['unsolvable', 'unique', 'ambiguous'] as const)[solveUnique(grid).count];

/** Cells whose value is in their row, column or box twice: the ones to check. */
export function conflicts(grid: Grid): [number, number][] {
  return grid.flatMap((row, r) => row.flatMap((value, c): [number, number][] =>
    (value && !isValidPlacement(grid, r, c, value) ? [[r, c]] : [])));
}

/** The first solution found, or null. */
export function solve(grid: Grid, maxNodes = MAX_NODES): Grid | null {
  return search(grid, 1, maxNodes).found[0] ?? null;
}

/** Empty cells whose value differs between solutions; null if the node budget
 * (over all searches) runs out before every cell is settled. */
export function undeterminedCells(grid: Grid, solution: Grid, maxNodes = 200_000): [number, number][] | null {
  const size = grid.length;
  const marked = new Set<number>();
  let budget = maxNodes;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (grid[r][c] || marked.has(r * size + c)) continue;
      for (let value = 1; value <= size; value++) {
        if (value === solution[r][c] || !isValidPlacement(grid, r, c, value)) continue;
        const trial = grid.map((row) => row.slice());
        trial[r][c] = value;
        const { found, exhausted, nodes } = search(trial, 1, budget);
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

function bitCount(x: number): number {
  let n = 0;
  for (; x; x &= x - 1) n++;
  return n;
}

const BUDGET_EXHAUSTED = Symbol('budget exhausted');

/** Find up to `limit` solutions. */
export function search(grid: Grid, limit: number, maxNodes: number): Search {
  const size = grid.length;
  const [boxRows, boxCols] = BOXES[size]; // as many boxes side by side as a box has rows
  const allValues = ((1 << size) - 1) << 1; // bits 1..size
  const rows = new Int32Array(size);
  const cols = new Int32Array(size);
  const boxes = new Int32Array(size);
  const used = [rows, cols, boxes];
  const empties: [number, number, number][] = [];
  const cells = grid.map((row) => row.slice());
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const b = Math.floor(r / boxRows) * boxRows + Math.floor(c / boxCols);
      const value = cells[r][c];
      if (value === 0) {
        empties.push([r, c, b]);
        continue;
      }
      const bit = 1 << value;
      if ((rows[r] | cols[c] | boxes[b]) & bit) return { found: [], exhausted: false, nodes: 0 };
      rows[r] |= bit;
      cols[c] |= bit;
      boxes[b] |= bit;
    }
  }

  const found: Grid[] = [];
  let nodes = 0;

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
      const [r, c, b] = empties[i];
      const mask = allValues & ~(rows[r] | cols[c] | boxes[b]);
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
    const [r, c, b] = cell;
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
      cells[r][c] = 31 - Math.clz32(bit);
      done = recurse();
      rows[r] ^= bit;
      cols[c] ^= bit;
      boxes[b] ^= bit;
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
export function isValidPlacement(grid: Grid, row: number, col: number, value: number): boolean {
  if (value === 0) return true;
  const n = grid.length;
  for (let k = 0; k < n; k++) {
    if (k !== col && grid[row][k] === value) return false;
    if (k !== row && grid[k][col] === value) return false;
  }
  const [boxRows, boxCols] = BOXES[n];
  const r0 = Math.floor(row / boxRows) * boxRows;
  const c0 = Math.floor(col / boxCols) * boxCols;
  for (let r = r0; r < r0 + boxRows; r++) {
    for (let c = c0; c < c0 + boxCols; c++) if ((r !== row || c !== col) && grid[r][c] === value) return false;
  }
  return true;
}

/** Is this a 6x6, 9x9 or 16x16 grid of 0..size? */
export function isGrid(grid: unknown): grid is Grid {
  if (!Array.isArray(grid)) return false;
  const n = grid.length;
  return isSize(n) && grid.every((row) => Array.isArray(row) && row.length === n
    && row.every((cell) => Number.isInteger(cell) && cell >= 0 && cell <= n));
}
