"""Tests for Sudoku solver."""

import json
import random
from pathlib import Path

from backend.solver.backtracking import (
    CLASSIC, UNIQUE, UNSOLVABLE, Cage, Rules, SudokuSolver, _search, conflicts, doubtful_cages, is_valid_grid, solve, solve_givens,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSudokuSolver:
    """Tests for the backtracking solver."""

    def test_solve_easy_puzzle(self):
        """Test solving an easy Sudoku puzzle."""
        grid = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        solver = SudokuSolver()
        result = solver.solve(grid)

        assert result is not None
        assert len(result) == 9
        assert all(len(row) == 9 for row in result)
        # Check no zeros in solution
        assert all(all(cell != 0 for cell in row) for row in result)

    def test_solve_convenience_function(self):
        """Test the convenience solve function."""
        grid = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        result = solve(grid)
        assert result is not None

    def test_unsolvable_puzzle(self):
        """Test that an invalid puzzle returns None."""
        grid = [
            [5, 5, 0, 0, 7, 0, 0, 0, 0],  # Duplicate 5 in row
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        solver = SudokuSolver()
        result = solver.solve(grid)
        assert result is None

    def test_already_solved_puzzle(self):
        """Test that a solved puzzle is returned as-is."""
        grid = [
            [5, 3, 4, 6, 7, 8, 9, 1, 2],
            [6, 7, 2, 1, 9, 5, 3, 4, 8],
            [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3],
            [4, 2, 6, 8, 5, 3, 7, 9, 1],
            [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4],
            [2, 8, 7, 4, 1, 9, 6, 3, 5],
            [3, 4, 5, 2, 8, 6, 1, 7, 9],
        ]

        solver = SudokuSolver()
        result = solver.solve(grid)
        assert result == grid

    def test_count_solutions(self):
        """Test counting solutions."""
        grid = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        solver = SudokuSolver()
        count = solver.count_solutions(grid)
        assert count == 1

    def test_count_solutions_returns_zero_for_invalid_givens(self):
        """Invalid givens should not report any solution."""
        grid = [
            [5, 5, 0, 0, 7, 0, 0, 0, 0],  # Duplicate 5 in row
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        solver = SudokuSolver()
        assert solver.count_solutions(grid) == 0

    def test_is_valid_grid_valid(self):
        """Test validation of valid grid."""
        grid = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]

        assert is_valid_grid(grid) is True

    def test_is_valid_grid_invalid_size(self):
        """Test validation rejects wrong size grids."""
        assert is_valid_grid([[1, 2, 3]]) is False
        assert is_valid_grid([]) is False

    def test_is_valid_grid_invalid_values(self):
        """Test validation rejects invalid cell values."""
        grid = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 10, 0, 7, 9],  # 10 is invalid
        ]

        assert is_valid_grid(grid) is False

    def test_empty_grid(self):
        """Test solving an empty grid (should find a solution)."""
        grid = [[0] * 9 for _ in range(9)]

        solver = SudokuSolver()
        result = solver.solve(grid)

        # Empty grid should have many solutions but should find one
        assert result is not None
        assert all(all(cell != 0 for cell in row) for row in result)


def test_solve_unique_rejects_ambiguous_puzzle():
    empty = [[0] * 9 for _ in range(9)]
    solution, count = SudokuSolver().solve_unique(empty)
    assert solution is None and count == 2


# An uploaded puzzle with two solutions: 1 and 2 swap in r8-9 c6/c8.
AMBIGUOUS = [
    [0, 0, 0, 5, 0, 0, 0, 4, 3], [4, 0, 0, 1, 6, 8, 7, 0, 9], [5, 9, 0, 0, 0, 4, 0, 8, 6],
    [8, 3, 4, 0, 1, 0, 5, 0, 2], [0, 0, 1, 2, 0, 5, 6, 3, 0], [0, 0, 0, 9, 8, 0, 0, 7, 0],
    [2, 1, 0, 8, 7, 0, 3, 0, 0], [0, 6, 9, 4, 0, 0, 8, 0, 0], [7, 0, 0, 6, 3, 0, 0, 0, 5],
]


SWAPPED = [[7, 5], [7, 7], [8, 5], [8, 7]]


def test_undetermined_cells_are_those_that_differ_between_solutions():
    solver = SudokuSolver()
    solution = solver.solve(AMBIGUOUS)
    assert solver.undetermined_cells(AMBIGUOUS, solution) == [tuple(cell) for cell in SWAPPED]
    empty = [[0] * 9 for _ in range(9)]
    assert len(solver.undetermined_cells(empty, solver.solve(empty))) == 81
    assert solver.undetermined_cells(empty, solver.solve(empty), max_nodes=10) is None


def test_solve_endpoint_returns_a_solution_however_many_there_are():
    from fastapi.testclient import TestClient
    from backend.main import app

    with TestClient(app) as client:
        for grid, open_cells in ((AMBIGUOUS, SWAPPED), ([[0] * 9 for _ in range(9)], None)):
            body = client.post("/api/v1/sudoku:solve", json={"grid": {"cells": grid}}).json()
            assert body["success"] and body["status"] == "ambiguous"
            solved = body["solved"]
            assert all(v for row in solved for v in row) and is_valid_grid(solved)
            assert all(solved[r][c] == grid[r][c] for r in range(9) for c in range(9) if grid[r][c])
            if open_cells:
                assert body["undetermined"] == open_cells
            else:
                assert len(body["undetermined"]) == 81


# A 16x16 upload (values 10-16 are the letters A-G), with one solution.
PUZZLE_16 = [
    [0, 0, 0, 15, 12, 13, 16, 7, 0, 0, 4, 0, 0, 6, 1, 0], [0, 0, 3, 9, 10, 0, 1, 8, 7, 15, 0, 0, 16, 4, 0, 0],
    [13, 0, 1, 4, 9, 15, 0, 0, 0, 0, 12, 5, 8, 0, 2, 0], [10, 0, 0, 16, 0, 4, 2, 0, 13, 0, 8, 0, 7, 0, 3, 9],
    [11, 6, 0, 0, 0, 0, 0, 0, 15, 3, 14, 13, 0, 12, 8, 16], [0, 0, 0, 13, 15, 12, 0, 0, 1, 0, 0, 8, 0, 0, 6, 0],
    [7, 0, 12, 0, 0, 0, 6, 0, 0, 0, 2, 10, 14, 3, 5, 0], [0, 9, 0, 0, 5, 8, 11, 3, 12, 6, 7, 0, 2, 10, 13, 1],
    [0, 0, 8, 3, 2, 6, 4, 0, 0, 0, 16, 9, 1, 0, 10, 7], [14, 0, 4, 0, 8, 3, 0, 0, 2, 7, 0, 11, 13, 16, 0, 0],
    [5, 16, 0, 6, 0, 7, 0, 11, 8, 0, 0, 15, 0, 2, 0, 0], [1, 2, 0, 7, 0, 5, 0, 0, 0, 10, 0, 0, 11, 0, 9, 12],
    [0, 0, 2, 8, 4, 0, 12, 15, 0, 0, 0, 0, 10, 14, 0, 0], [9, 0, 0, 0, 6, 0, 0, 0, 16, 0, 3, 0, 0, 13, 0, 8],
    [3, 0, 0, 5, 7, 0, 0, 9, 6, 0, 0, 0, 15, 0, 11, 0], [0, 0, 0, 11, 0, 0, 0, 10, 4, 0, 0, 2, 6, 0, 0, 5],
]


def test_solves_a_16x16_puzzle_uniquely():
    solution, count = SudokuSolver().solve_unique(PUZZLE_16)
    assert count == 1 and is_valid_grid(solution)
    assert sorted(solution[0]) == list(range(1, 17))
    assert all(solution[r][c] == PUZZLE_16[r][c] for r in range(16) for c in range(16) if PUZZLE_16[r][c])


def test_16x16_boxes_are_4x4():
    grid = [[0] * 16 for _ in range(16)]
    grid[0][0] = grid[3][3] = 16  # same 4x4 box, different row and column
    assert not is_valid_grid(grid)
    grid[3][3], grid[4][4] = 0, 16  # next box
    assert is_valid_grid(grid)


PUZZLE_6 = [[1, 5, 0, 0, 0, 3], [0, 3, 0, 0, 2, 0], [0, 6, 0, 0, 1, 0], [3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 1], [0, 0, 3, 2, 0, 0]]
SOLUTION_6 = [[1, 5, 2, 4, 6, 3], [4, 3, 6, 1, 2, 5], [5, 6, 4, 3, 1, 2], [3, 2, 1, 5, 4, 6], [2, 4, 5, 6, 3, 1], [6, 1, 3, 2, 5, 4]]


def test_solves_a_6x6_puzzle_uniquely():
    assert SudokuSolver().solve_unique(PUZZLE_6) == (SOLUTION_6, 1)


def test_6x6_boxes_are_two_rows_by_three_columns():
    grid = [[0] * 6 for _ in range(6)]
    grid[0][0] = grid[1][2] = 6  # the same box
    assert conflicts(grid) == [(0, 0), (1, 2)]
    grid[1][2], grid[1][3] = 0, 6  # the box to its right
    assert is_valid_grid(grid)
    grid[1][3], grid[2][1] = 0, 6  # the box below
    assert is_valid_grid(grid)
    grid[5][5] = 7
    assert not is_valid_grid(grid)


def test_the_solver_says_what_it_thinks_of_givens_and_leaves_them():
    unique = solve_givens(PUZZLE_16)
    assert unique.status == UNIQUE and unique.givens is PUZZLE_16
    assert len(unique.hints) == sum(value == 0 for row in PUZZLE_16 for value in row)

    ambiguous = solve_givens(AMBIGUOUS)
    assert (ambiguous.status, ambiguous.solution, ambiguous.hints) == ("ambiguous", None, [])

    clash = [row[:] for row in PUZZLE_16]
    clash[0][0] = clash[0][3]
    assert solve_givens(clash).status == UNSOLVABLE
    assert (0, 0) in conflicts(clash) and (0, 3) in conflicts(clash)
    assert conflicts(PUZZLE_16) == []


# Killer and jigsaw: rules beside the givens.
JIGSAW_6 = ((0, 0, 0, 1, 1, 1), (0, 0, 2, 2, 1, 1), (0, 2, 2, 2, 2, 1), (3, 3, 3, 4, 4, 4), (3, 3, 5, 5, 4, 4), (3, 5, 5, 5, 5, 4))


def keeps(rules: Rules, solution) -> bool:
    size = len(solution)
    whole = set(range(1, size + 1))
    regions = rules.region_of(size)
    cells = [(r, c) for r in range(size) for c in range(size)]
    return (
        all(set(row) == whole for row in solution) and all(set(col) == whole for col in zip(*solution))
        and all({solution[r][c] for r, c in cells if regions[r][c] == k} == whole for k in range(size))
        and all(len({solution[r][c] for r, c in cage.cells}) == len(cage.cells)
                and sum(solution[r][c] for r, c in cage.cells) == cage.total for cage in rules.cages)
    )


def cages_of(solution, rng: random.Random) -> tuple[Cage, ...]:
    """Dominoes and single cells over the whole grid, with the totals of `solution`."""
    size, left, cages = len(solution), {(r, c) for r in range(len(solution)) for c in range(len(solution))}, []
    for r in range(size):
        for c in range(size):
            if (r, c) not in left:
                continue
            near = [p for p in ((r, c + 1), (r + 1, c)) if p in left]
            cells = [(r, c)] + ([rng.choice(near)] if near and rng.random() < 0.8 else [])
            left -= set(cells)
            cages.append(Cage(tuple(cells), sum(solution[a][b] for a, b in cells)))
    return tuple(cages)


def test_killers_are_solved_by_their_cages_alone():
    rng = random.Random(5)
    for _ in range(20):
        rules = Rules(cages_of(SOLUTION_6, rng))
        found, count = SudokuSolver(rules=rules).solve_unique([[0] * 6 for _ in range(6)])
        if count == 1:
            assert found == SOLUTION_6
        assert keeps(rules, SudokuSolver(rules=rules).solve([[0] * 6 for _ in range(6)]))


def test_the_real_variants_have_one_solution_each():
    steps = json.loads((REPO_ROOT / "tests" / "fixtures" / "variant_steps.json").read_text())
    for name in ("labels", "dev_labels"):
        for key, label in json.loads((REPO_ROOT / "data" / "variants" / f"{name}.json").read_text()).items():
            rules = Rules(
                tuple(Cage(tuple(divmod(i, 9) for i in cage["cells"]), cage["sum"]) for cage in label.get("cages", [])),
                tuple(tuple(int(v) - 1 for v in row) for row in label["regions"]) if "regions" in label else None,
            )
            givens = [[int(v) for v in row] for row in label["givens"]]
            solved = solve_givens(givens, rules)
            assert solved.status == UNIQUE and keeps(rules, solved.solution), key
            assert _search(givens, 2, 100_000, rules)[2] == steps[key], "recognizer/test/solver.test.ts expects as many"
            assert conflicts(givens, rules) == [] and doubtful_cages(givens, rules.cages) == [], key


def test_a_jigsaw_has_its_own_regions():
    rules = Rules(regions=JIGSAW_6)
    solution = solve([[0] * 6 for _ in range(6)], rules)
    assert keeps(rules, solution) and not keeps(CLASSIC, solution)
    grid = [[0] * 6 for _ in range(6)]
    grid[1][2] = grid[2][4] = 5  # one region, but two boxes
    assert conflicts(grid, rules) == [(1, 2), (2, 4)] and conflicts(grid) == []


def test_a_digit_twice_in_a_cage_is_a_conflict():
    rules = Rules((Cage(((0, 2), (0, 3), (1, 3)), 9),))
    grid = [[0] * 6 for _ in range(6)]
    grid[0][2] = grid[1][3] = 4
    assert conflicts(grid, rules) == [(0, 2), (1, 3)] and conflicts(grid) == []


def test_a_total_that_no_digits_reach_is_pointed_out_and_left_as_it_is():
    cages = (Cage(((0, 0), (0, 1)), 12), Cage(((0, 2), (0, 3)), 11), Cage(((5, 0), (5, 1)), 7))
    grid = [[0] * 6 for _ in range(6)]
    grid[5][0] = 6
    assert doubtful_cages(grid, cages) == [0]  # 5 + 6 = 11 at most
    grid[5][0] = 0
    grid[0][2] = 1
    assert doubtful_cages(grid, cages) == [0, 1]
    assert solve_givens(grid, Rules(cages)).status == UNSOLVABLE
    assert cages[0].total == 12


def test_solve_endpoint_takes_cages_and_regions():
    from fastapi.testclient import TestClient
    from backend.main import app

    empty = [[0] * 6 for _ in range(6)]
    with TestClient(app) as client:
        solve = lambda rules: client.post("/api/v1/sudoku:solve", json={"grid": {"cells": empty}, "rules": rules})
        singles = [{"cells": [[r, c]], "total": SOLUTION_6[r][c]} for r in range(6) for c in range(6)]
        body = solve({"cages": singles}).json()
        assert body["status"] == "unique" and body["solved"] == SOLUTION_6
        body = solve({"cages": [{"cells": [[0, 0], [0, 1]], "total": 12}]}).json()
        assert body["status"] == "unsolvable" and body["doubtful"] == [0] and body["conflicts"] == []
        assert solve({"regions": [list(row) for row in JIGSAW_6]}).json()["success"]
        for wrong in ({"cages": singles + singles[:1]}, {"cages": [{"cells": [[0, 6]], "total": 3}]}, {"regions": empty}):
            assert solve(wrong).status_code == 422


def test_undetermined_cells_of_a_killer():
    rules = Rules(tuple(Cage((cell,), SOLUTION_6[cell[0]][cell[1]]) for cell in (
        (r, c) for r in range(6) for c in range(6) if (r, c) not in ((0, 0), (0, 1), (4, 0), (4, 1)))))
    solver = SudokuSolver(rules=rules)
    empty = [[0] * 6 for _ in range(6)]
    assert solver.count_solutions(empty) == 1 and solver.undetermined_cells(empty, SOLUTION_6) == []
