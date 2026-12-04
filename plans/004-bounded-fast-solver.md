# 004 — Make the solver fast, and give up cleanly on hopeless boards

- **Status:** TODO
- **Written against:** commit `480deb7` (plans 001–003 may or may not be applied; this plan does not depend on them)
- **Effort:** M · **Risk:** low (behaviour is checked against the existing solver's results)
- **Depends on:** nothing. **Blocks:** 005 (005 uses `iter_solutions`, added here).

## Why

`backend/app/services/solver.py` fills empty cells in reading order and tries 1–9 in each. Some
boards that pass every validation check (right shape, no conflicting digits) make it run for
minutes. Measured: both boards below were still running after 45 s. A single `POST /api/sudoku/solve`
with one of them ties up a server worker — a denial-of-service with a 1 KB request.

The fix has two parts:
1. **Fill the most constrained cell first** (the empty cell with the fewest possible digits), with
   the digits used in each row, column and box kept as bit masks. The hard solvable board drops
   from >45 s to ~0.1 s.
2. **A step limit.** Some boards still need millions of steps to prove there is no solution. After
   `MAX_STEPS = 500_000` placements the solver raises `SolveLimitError`, and `/solve` returns 422.
   Measured: giving up takes ~0.6 s.

The solver is also changed to yield solutions one at a time (`iter_solutions`), which plan 005
uses to detect puzzles with more than one solution.

## Setup

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```

**Baseline:** record the count (36 passed on `480deb7`; 50 passed if plans 001–003 are applied).
Your done criteria are "baseline + 4" passed.

## Scope

- **Modify:** `backend/app/services/solver.py` (rewrite), `backend/app/routes/sudoku_routes.py`
  (`solve()` only), `backend/tests/boards.py` (append), `backend/tests/test_solver.py`,
  `backend/tests/test_routes.py`, `README.md` (one table row)
- **Do not touch:** `backend/app/utils/helpers.py` (`find_conflicts` stays the conflict check), the
  scan code, the model.

## Current code

`backend/app/services/solver.py` (86 lines) exports `SudokuBoard`, `is_valid`, `find_empty_cell`
and `solve_sudoku(board)`. `solve_sudoku` solves in place and returns the board, or `None`. Only
two places import from it — check with:

```bash
grep -rn "services.solver\|from .solver\|import solver" backend
```
Expected: `backend/app/routes/sudoku_routes.py` and `backend/tests/test_solver.py`, both importing
only `solve_sudoku`. If anything else imports `is_valid` or `find_empty_cell`, STOP and report.

`backend/app/routes/sudoku_routes.py`, in `solve()`:

```python
    conflicts = find_conflicts(board)
    if conflicts:
        return error("The board has conflicting givens.", 422, conflicts=conflicts)

    # solve_sudoku modifies its argument in place, so pass it a copy
    solution = solve_sudoku([row[:] for row in board])

    if solution is None:
        return error("The provided Sudoku puzzle has no valid solution.", 422)
```

The import line is `from app.services.solver import solve_sudoku`.
`error(message, status_code, **extra)` builds `{"status": "error", "message": ..., **extra}`.

## Steps

### 1. Replace `backend/app/services/solver.py` entirely with

```python
from typing import Iterator, List, Optional

# Type alias for a 9x9 Sudoku board
SudokuBoard = List[List[int]]

# Bits 1-9 set: every digit is still possible
ALL_DIGITS = 0b1111111110

# The search gives up after placing this many digits. Real puzzles need far
# fewer; the limit stops a crafted board from tying up the server.
MAX_STEPS = 500_000


class SolveLimitError(Exception):
    """The search placed MAX_STEPS digits without finishing."""


def iter_solutions(board: SudokuBoard, max_steps: int = MAX_STEPS) -> Iterator[SudokuBoard]:
    """
    Yield every solution of a board, as new boards. The input is not changed.
    Raises SolveLimitError once more than max_steps digits have been placed.

    The givens must not conflict with each other (see helpers.find_conflicts).
    Digits used in each row, column and box are kept as bit masks (bit d set
    means digit d is used), and the search always fills the empty cell with
    the fewest possible digits next.
    """
    grid = [row[:] for row in board]
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    empty = []
    steps = 0

    for r in range(9):
        for c in range(9):
            b = 3 * (r // 3) + c // 3
            if grid[r][c] == 0:
                empty.append((r, c, b))
            else:
                bit = 1 << grid[r][c]
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit

    def search():
        nonlocal steps
        if not empty:
            yield [row[:] for row in grid]
            return

        # Pick the empty cell with the fewest possible digits
        best_index, best_options, best_count = 0, 0, 10
        for index, (r, c, b) in enumerate(empty):
            options = ALL_DIGITS & ~(rows[r] | cols[c] | boxes[b])
            count = bin(options).count("1")
            if count < best_count:
                best_index, best_options, best_count = index, options, count
                if count <= 1:
                    break

        cell = empty.pop(best_index)
        r, c, b = cell
        options = best_options
        while options:
            bit = options & -options  # lowest remaining digit
            options -= bit

            steps += 1
            if steps > max_steps:
                raise SolveLimitError()

            grid[r][c] = bit.bit_length() - 1
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

            yield from search()

            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit

        grid[r][c] = 0
        empty.insert(best_index, cell)

    yield from search()


def solve_sudoku(board: SudokuBoard) -> Optional[SudokuBoard]:
    """
    Solve the board in place and return it. If there is no solution, return
    None and leave the board unchanged. Raises SolveLimitError if the search
    gives up.
    """
    solution = next(iter_solutions(board), None)
    if solution is None:
        return None

    for row, solved_row in zip(board, solution):
        row[:] = solved_row
    return board
```

Notes for review:
- **Requires conflict-free givens.** With duplicate givens the bit masks would hide the clash and
  the result would be wrong. The route already rejects conflicts (`find_conflicts`) before solving;
  keep that order.
- When the search backtracks out of a cell it restores `grid[r][c] = 0` and re-inserts the cell at
  the same index, so the `empty` list is unchanged after each call returns.
- Python's default recursion limit (1000) is not a concern: depth is at most 81.

Verify: `../venv/bin/python -c "from app.services.solver import solve_sudoku, iter_solutions, SolveLimitError, MAX_STEPS; print(MAX_STEPS)"` prints `500000`.

### 2. Append two boards to `backend/tests/boards.py`

Add at the end of the file (after `unsolvable_board`), with two blank lines before:

```python
def board_from_string(text):
    """81 characters, row by row; '.' is an empty cell."""
    return [[0 if ch == "." else int(ch) for ch in text[i:i + 9]] for i in range(0, 81, 9)]


# Both are very slow for a solver that fills cells in reading order
HARD_PUZZLE = board_from_string(
    "..............3.85..1.2.......5.7.....4...1...9.......5......73..2.1........4...9"
)
HARD_UNSOLVABLE = board_from_string(
    ".....5.8....6.1.43..........1.5........1.6...3.......553.....61........4........."
)
```

Copy the two 81-character strings exactly; check with
`../venv/bin/python -c "from tests.boards import *; from app.utils.helpers import find_conflicts; print(find_conflicts(HARD_PUZZLE), find_conflicts(HARD_UNSOLVABLE))"` → `[] []`.

### 3. Route: catch `SolveLimitError` in `solve()`

- Import line becomes: `from app.services.solver import SolveLimitError, solve_sudoku`
- Replace the two lines starting `# solve_sudoku modifies its argument in place` with:

```python
    try:
        # solve_sudoku modifies its argument in place, so pass it a copy
        solution = solve_sudoku([row[:] for row in board])
    except SolveLimitError:
        return error("The puzzle is too hard to solve within the time limit.", 422)
```

The `if solution is None:` block and the success response stay as they are.

### 4. Tests in `backend/tests/test_solver.py`

- Change the imports at the top to (standard library first, then third party, then project):

```python
import time

import pytest

from app.services.solver import SolveLimitError, iter_solutions, solve_sudoku
from app.utils.helpers import find_conflicts, is_valid_sudoku_board

from .boards import HARD_PUZZLE, HARD_UNSOLVABLE, PUZZLE, SOLUTION, empty_board, unsolvable_board
```

- Replace `test_unsolvable_board_returns_none` and add three tests right after it:

```python
def test_unsolvable_board_returns_none():
    board = unsolvable_board()
    assert solve_sudoku(board) is None
    assert board == unsolvable_board()


def test_hard_puzzle_is_fast():
    start = time.perf_counter()
    solution = solve_sudoku([row[:] for row in HARD_PUZZLE])
    assert time.perf_counter() - start < 2
    assert solution is not None
    assert find_conflicts(solution) == []
    assert all(given in (0, value) for given_row, row in zip(HARD_PUZZLE, solution) for given, value in zip(given_row, row))


def test_hopeless_board_gives_up_quickly():
    start = time.perf_counter()
    with pytest.raises(SolveLimitError):
        solve_sudoku([row[:] for row in HARD_UNSOLVABLE])
    assert time.perf_counter() - start < 3


def test_iter_solutions_leaves_input_unchanged():
    board = [row[:] for row in PUZZLE]
    assert list(iter_solutions(board)) == [SOLUTION]
    assert board == PUZZLE
```

### 5. Test in `backend/tests/test_routes.py`

- Change `from .boards import PUZZLE, SOLUTION, empty_board, unsolvable_board` to
  `from .boards import HARD_UNSOLVABLE, PUZZLE, SOLUTION, empty_board, unsolvable_board`.
- Add after `test_solve_unsolvable`:

```python
def test_solve_gives_up_on_hopeless_board(client):
    assert_error(solve(client, HARD_UNSOLVABLE), 422)
```

### 6. README

In `README.md`, in the Errors table, change the row
`| 422 | The board can't be solved |` to
`| 422 | The board can't be solved, or is too hard to solve within the time limit |`.

### 7. Verify

```bash
cd backend && ../venv/bin/python -m pytest tests -q --durations=3
```
Expected: baseline + 4 passed (40 on `480deb7` alone; 54 with plans 001–003). The slowest two
durations are the give-up tests at roughly 0.5–0.7 s each.

## Done criteria

- [ ] All tests pass; count = baseline + 4.
- [ ] `grep -n "def is_valid\b\|def find_empty_cell" backend/app/services/solver.py` → no output.
- [ ] `git diff --stat` touches only the files in Scope.

## Escape hatches

- If `test_hard_puzzle_is_fast` or `test_hopeless_board_gives_up_quickly` fails on time, STOP and
  report the measured time and machine. Do not raise the time limits or lower `MAX_STEPS` without
  reporting: `HARD_PUZZLE` needs roughly 100,000 steps, so `MAX_STEPS` must stay well above that.
- If `test_solves_known_puzzle` fails, the rewrite has a bug — compare against the code above
  character by character before changing anything else.

## Maintenance

- About 2% of random sparse boards (12–30 random givens, no conflicts) hit the limit; those are
  boards a person would not enter. Real puzzles finish in milliseconds.
- `MAX_STEPS` bounds CPU time per request (~1.2 µs per step on the machine measured). If you move to
  a slower host, keep give-up time under ~1 s.
- Plan 005 changes `solve()` to call `iter_solutions` directly; `solve_sudoku` stays for other callers.
