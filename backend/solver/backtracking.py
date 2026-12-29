"""Sudoku solver: bitmask backtracking with the MRV heuristic.

Grids are 6x6, 9x9 or 16x16 (values 1-16, shown as 1-9 and A-G); 0 is an empty
cell. Rules say what a variant changes: a killer's cages, a jigsaw's regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import combinations

Grid = list[list[int]]

BOXES = {6: (2, 3), 9: (3, 3), 16: (4, 4)}  # rows and columns of a box, by the size of the grid
SIZES = tuple(BOXES)
UNIQUE, AMBIGUOUS, UNSOLVABLE = "unique", "ambiguous", "unsolvable"


@dataclass(frozen=True)
class Cage:
    """Cells of a killer that hold different digits adding up to `total`."""

    cells: tuple[tuple[int, int], ...]
    total: int


@dataclass(frozen=True)
class Rules:
    """What a puzzle's rules add to rows and columns."""

    cages: tuple[Cage, ...] = ()
    regions: tuple[tuple[int, ...], ...] | None = None  # the region of each cell, from 0; None: boxes

    def region_of(self, size: int) -> tuple[tuple[int, ...], ...]:
        return self.regions or _boxes(size)


CLASSIC = Rules()


@cache
def _boxes(size: int) -> tuple[tuple[int, ...], ...]:
    box_rows, box_cols = BOXES[size]  # as many boxes side by side as a box has rows
    return tuple(tuple((r // box_rows) * box_rows + c // box_cols for c in range(size)) for r in range(size))


@cache
def cage_options(size: int, cells: int, total: int) -> tuple[int, ...]:
    """The sets of `cells` different digits up to `size` that add up to `total`, as bitmasks."""
    return tuple(sum(1 << d for d in digits) for digits in combinations(range(1, size + 1), cells) if sum(digits) == total)


@dataclass
class Solved:
    """What the solver says about givens. It never changes them, nor the rules read with them."""

    givens: Grid
    status: str
    solution: Grid | None  # set only when it is the only one

    @property
    def hints(self) -> list[dict[str, int]]:
        """The solution's digits for the empty cells."""
        if self.solution is None:
            return []
        size = len(self.givens)
        return [
            {"row": r, "col": c, "digit": self.solution[r][c]}
            for r in range(size) for c in range(size) if self.givens[r][c] == 0
        ]


def solve_givens(givens: Grid, rules: Rules = CLASSIC) -> Solved:
    solution, count = SudokuSolver(rules=rules).solve_unique(givens)
    return Solved(givens, (UNSOLVABLE, UNIQUE, AMBIGUOUS)[count], solution)


def conflicts(grid: Grid, rules: Rules = CLASSIC) -> list[tuple[int, int]]:
    """Cells whose value is in their row, column, region or cage twice: the ones to check."""
    size = len(grid)
    return [
        (r, c) for r in range(size) for c in range(size)
        if grid[r][c] and not is_valid_placement(grid, r, c, grid[r][c], rules)
    ]


def doubtful_cages(grid: Grid, cages: tuple[Cage, ...]) -> list[int]:
    """Cages whose total no digits reach beside their givens: a misread total, or a given to check."""
    size, doubtful = len(grid), []
    for k, cage in enumerate(cages):
        given = sum({1 << grid[r][c] for r, c in cage.cells if grid[r][c]})
        if not any(option & given == given for option in cage_options(size, len(cage.cells), cage.total)):
            doubtful.append(k)
    return doubtful


class SudokuSolver:
    """Solves Sudoku puzzles using backtracking."""

    def __init__(self, max_nodes: int = 100_000, rules: Rules = CLASSIC):
        self.max_nodes = max_nodes
        self.rules = rules

    def solve(self, grid: Grid) -> Grid | None:
        """Return the first solution found, or None."""
        found, _, _ = _search(grid, 1, self.max_nodes, self.rules)
        return found[0] if found else None

    def count_solutions(self, grid: Grid, max_count: int = 2) -> int:
        """Count solutions up to max_count.

        An exhausted node budget counts as max_count: uniqueness was not proven.
        """
        found, exhausted, _ = _search(grid, max_count, self.max_nodes, self.rules)
        return max_count if exhausted else len(found)

    def solve_unique(self, grid: Grid) -> tuple[Grid | None, int]:
        """Return (solution if unique else None, solution count capped at 2)."""
        found, exhausted, _ = _search(grid, 2, self.max_nodes, self.rules)
        count = 2 if exhausted else len(found)
        return (found[0] if count == 1 else None), count

    def undetermined_cells(
        self, grid: Grid, solution: Grid, max_nodes: int = 200_000,
    ) -> list[tuple[int, int]] | None:
        """Empty cells whose value differs between solutions of `grid`.

        `solution` is one solution. Each other value a cell could take is
        tried; a solution found with it marks every cell where it differs
        from `solution`. None if `max_nodes` (over all searches) runs out
        before every cell is settled.
        """
        size = len(grid)
        undetermined: set[tuple[int, int]] = set()
        budget = max_nodes
        for r in range(size):
            for c in range(size):
                if grid[r][c] or (r, c) in undetermined:
                    continue
                for value in range(1, size + 1):
                    if value == solution[r][c] or not is_valid_placement(grid, r, c, value, self.rules):
                        continue
                    grid[r][c] = value
                    try:
                        found, exhausted, nodes = _search(grid, 1, budget, self.rules)
                    finally:
                        grid[r][c] = 0
                    budget -= nodes
                    if exhausted:
                        return None
                    if found:
                        undetermined.update(
                            (i, j) for i in range(size) for j in range(size)
                            if found[0][i][j] != solution[i][j]
                        )
                        break
        return sorted(undetermined)


class _BudgetExhausted(Exception):
    pass


def _search(grid: Grid, limit: int, max_nodes: int, rules: Rules = CLASSIC) -> tuple[list[Grid], bool, int]:
    """Find up to `limit` solutions. Returns (solutions, budget_exhausted, nodes)."""
    size = len(grid)
    region_of = rules.region_of(size)
    all_values = ((1 << size) - 1) << 1  # bits 1..size
    rows, cols, boxes = [0] * size, [0] * size, [0] * size
    # Cells in no cage share the last one, which takes any digits.
    cage_of = {cell: k for k, cage in enumerate(rules.cages) for cell in cage.cells}
    free = len(rules.cages)
    options = [cage_options(size, len(cage.cells), cage.total) for cage in rules.cages]
    in_cage = [0] * (free + 1)  # digits in each cage
    reachable: list[dict[int, int]] = [{} for _ in options]  # by the digits in it, those that can join them
    empties: list[tuple[int, int, int, int]] = []
    cells = [list(row) for row in grid]
    for r in range(size):
        for c in range(size):
            b, k = region_of[r][c], cage_of.get((r, c), free)
            value = cells[r][c]
            if value == 0:
                empties.append((r, c, b, k))
                continue
            bit = 1 << value
            if (rows[r] | cols[c] | boxes[b]) & bit or k != free and in_cage[k] & bit:
                return [], False, 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            in_cage[k] |= bit
    if any(not any(option & in_cage[k] == in_cage[k] for option in options[k]) for k in range(free)):
        return [], False, 0

    def joining(k: int) -> int:
        """The digits that can join those in cage k on the way to its total."""
        inside = in_cage[k]
        mask = reachable[k].get(inside)
        if mask is None:
            mask = 0
            for option in options[k]:
                if option & inside == inside:
                    mask |= option
            mask &= ~inside
            reachable[k][inside] = mask
        return mask

    found: list[Grid] = []
    nodes = 0

    def recurse() -> bool:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise _BudgetExhausted
        if not empties:
            found.append([row[:] for row in cells])
            return len(found) >= limit

        # Branch on the most constrained choice: a cell with the fewest
        # candidates (MRV), or a digit with only one place left in a unit.
        best_i, best_mask, best_n = 0, 0, size + 1
        masks = []
        for i, (r, c, b, k) in enumerate(empties):
            mask = all_values & ~(rows[r] | cols[c] | boxes[b])
            if k != free:
                mask &= joining(k)
            masks.append(mask)
            n = mask.bit_count()
            if n < best_n:
                best_i, best_mask, best_n = i, mask, n
                if n <= 1:
                    break
        if best_n == 0:
            return False
        if best_n > 1:
            for unit, used in enumerate((rows, cols, boxes)):
                groups: dict[int, list[int]] = {}
                for i, cell in enumerate(empties):
                    groups.setdefault(cell[unit], []).append(i)
                for u, members in groups.items():
                    missing = all_values & ~used[u]
                    while missing:
                        bit = missing & -missing
                        missing ^= bit
                        places = [i for i in members if masks[i] & bit]
                        if not places:
                            return False
                        if len(places) == 1:
                            best_i, best_mask, best_n = places[0], bit, 1
                            break
                    if best_n == 1:
                        break
                if best_n == 1:
                    break

        cell = empties[best_i]
        r, c, b, k = cell
        empties[best_i] = empties[-1]
        empties.pop()
        mask = best_mask
        done = False
        while mask and not done:
            bit = mask & -mask
            mask ^= bit
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            before = in_cage[k]
            in_cage[k] |= bit
            cells[r][c] = bit.bit_length() - 1
            done = recurse()
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            in_cage[k] = before
        cells[r][c] = 0
        empties.append(cell)
        empties[best_i], empties[-1] = empties[-1], empties[best_i]
        return done

    try:
        recurse()
    except _BudgetExhausted:
        return found, True, nodes
    return found, False, nodes


def solve(grid: Grid, rules: Rules = CLASSIC) -> Grid | None:
    """Convenience function to solve a Sudoku grid."""
    return SudokuSolver(rules=rules).solve(grid)


def is_grid(grid: Grid) -> bool:
    """Check that this is a grid of one of SIZES holding 0..size."""
    n = len(grid)
    return n in SIZES and all(len(row) == n and all(0 <= cell <= n for cell in row) for row in grid)


def is_rules(rules: Rules, size: int) -> bool:
    """Check that these are cages and regions of a grid of `size`. For what comes from outside."""
    cells = [cell for cage in rules.cages for cell in cage.cells]
    return (
        len(set(cells)) == len(cells) and all(0 <= r < size and 0 <= c < size for r, c in cells)
        and all(1 <= len(cage.cells) <= size and 1 <= cage.total <= size * (size + 1) // 2 for cage in rules.cages)
        and (rules.regions is None or [len(row) for row in rules.regions] == [size] * size
             and sorted(k for row in rules.regions for k in row) == sorted(list(range(size)) * size))
    )


def is_valid_grid(grid: Grid) -> bool:
    """Check that this is such a grid without duplicate givens."""
    return is_grid(grid) and not conflicts(grid)


def is_valid_placement(grid: Grid, row: int, col: int, val: int, rules: Rules = CLASSIC) -> bool:
    """Check whether placing *val* at (row, col) conflicts with existing values.

    Returns True for val == 0 (empty cell).
    """
    if val == 0:
        return True
    n, regions = len(grid), rules.region_of(len(grid))
    others = {(row, c) for c in range(n)} | {(r, col) for r in range(n)}
    others |= {(r, c) for r in range(n) for c in range(n) if regions[r][c] == regions[row][col]}
    others.update(*(cage.cells for cage in rules.cages if (row, col) in cage.cells))
    others.discard((row, col))
    return all(grid[r][c] != val for r, c in others)
