# 005 — Reject puzzles with more than one solution

- **Status:** TODO
- **Written against:** commit `480deb7`, plus plan 004 applied (001–003 optional)
- **Effort:** S · **Risk:** low
- **Depends on:** 004 (needs `iter_solutions` and `SolveLimitError`).

## Why

A proper Sudoku has exactly one solution. Today `POST /api/sudoku/solve` returns 200 "success" with
*a* solution even when there are many — including for an empty board. That hides mistakes: if the
photo scan misses a digit, the board often gains extra solutions, and the user gets a confident
answer that may not match their printed puzzle.

**Decided behaviour** (chosen by the maintainer): respond **422** with the message
`"The puzzle has more than one solution. Check for missing digits."` and include one valid
completion as `example_solution`, so a frontend can still show something.

## Setup

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```

**Baseline:** all passing (40 with only 004 applied; 54 with 001–004). If
`grep -n "def iter_solutions" backend/app/services/solver.py` prints nothing, STOP: plan 004 is missing.

## Scope

- **Modify:** `backend/app/routes/sudoku_routes.py` (`solve()` and imports), `backend/tests/test_routes.py`, `README.md`
- **Do not touch:** `solver.py`, `helpers.py`, the scan endpoint.

## Current code (after plan 004)

`backend/app/routes/sudoku_routes.py` imports (top of file) begin:

```python
import logging

from flask import Blueprint, request, jsonify

from app.services.solver import SolveLimitError, solve_sudoku
```

(If plans 002–003 are not applied, `import cv2` / `import numpy as np` also appear; leave them.)

End of `solve()`:

```python
    try:
        # solve_sudoku modifies its argument in place, so pass it a copy
        solution = solve_sudoku([row[:] for row in board])
    except SolveLimitError:
        return error("The puzzle is too hard to solve within the time limit.", 422)

    if solution is None:
        return error("The provided Sudoku puzzle has no valid solution.", 422)

    return jsonify({
        "status": "success",
        "solution": solution
    })
```

## Steps

### 1. Imports

- Add `from itertools import islice` directly under `import logging` (no blank line between them:
  both are standard library).
- Change `from app.services.solver import SolveLimitError, solve_sudoku` to
  `from app.services.solver import SolveLimitError, iter_solutions`.

### 2. Replace the end of `solve()` shown above with

```python
    try:
        # Look for a second solution too: a proper puzzle has exactly one, and
        # more usually means the scan missed a digit
        solutions = list(islice(iter_solutions(board), 2))
    except SolveLimitError:
        return error("The puzzle is too hard to solve within the time limit.", 422)

    if not solutions:
        return error("The provided Sudoku puzzle has no valid solution.", 422)

    if len(solutions) > 1:
        return error(
            "The puzzle has more than one solution. Check for missing digits.",
            422,
            example_solution=solutions[0],
        )

    return jsonify({
        "status": "success",
        "solution": solutions[0]
    })
```

`islice(..., 2)` stops the search after a second solution, so an empty board (billions of
solutions) still returns instantly. `iter_solutions` copies the board, so no copy is needed here.
The step limit from plan 004 covers the extra search for a second solution.

### 3. Tests in `backend/tests/test_routes.py`

- Add `from app.utils.helpers import find_conflicts` after `from app.services import ocr`.
- Add after `test_solve_unsolvable`:

```python
def test_solve_rejects_multiple_solutions(client):
    board = [row[:] for row in SOLUTION]
    # These four cells hold 6 and 7 in a rectangle, so they can swap
    for row, col in ((0, 3), (0, 4), (3, 3), (3, 4)):
        board[row][col] = 0

    body = assert_error(solve(client, board), 422)

    example = body["example_solution"]
    assert find_conflicts(example) == []
    assert all(given in (0, value) for given_row, row in zip(board, example) for given, value in zip(given_row, row))


def test_solve_rejects_empty_board(client):
    body = assert_error(solve(client, empty_board()), 422)
    assert "example_solution" in body
```

Do **not** change the four cells: they were checked to give exactly 2 solutions
(`SOLUTION[0][3] == 6`, `[0][4] == 7`, `[3][3] == 7`, `[3][4] == 6`). Most other sets of four
cells give only one.

### 4. README

In `README.md`:
- In the Errors table, extend the 422 row (as left by plan 004) to:
  `| 422 | The board has no solution, more than one solution, or is too hard to solve within the time limit |`
- After the paragraph and JSON example about `"conflicts"`, add:

  ````markdown
  If the puzzle has more than one solution (often a sign that the scan missed a digit), the 422 response includes one of them:

  ```json
  {"status": "error", "message": "The puzzle has more than one solution. Check for missing digits.", "example_solution": [[...], "..."]}
  ```
  ````

### 5. Verify

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```
Expected: baseline + 2 passed (42 with only 004; 56 with 001–004).

```bash
grep -n "solve_sudoku" backend/app/routes/sudoku_routes.py
```
Expected: no output (the route uses `iter_solutions` now).

## Done criteria

- [ ] All tests pass; count = baseline + 2.
- [ ] `test_solve_success` still returns 200 with `SOLUTION` (unique puzzle unaffected).
- [ ] `git diff --stat` touches only the three files in Scope.

## Escape hatches

- If `test_solve_success` starts returning 422, STOP: `PUZZLE` is a unique puzzle, so that means
  `iter_solutions` yields duplicates. Report it rather than working around it.

## Maintenance

- This is an API behaviour change: a client that sent incomplete boards and accepted any answer now
  gets 422. There is no frontend yet, so nothing in this repo depends on the old behaviour.
- A future frontend should show `example_solution` with a warning, and highlight empty cells for
  the user to check against the photo.
