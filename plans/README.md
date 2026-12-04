# Improvement plans

Written by an advisor pass on 2026-12-03 against commit `480deb7` (branch
`fix/scan-accuracy-and-validation`). Each plan is self-contained: read only the plan you are executing.

Every plan's code was applied and tested in a scratch copy of the repo before it was written; the
expected test counts in each plan come from those runs.

## Order and status

| Plan | What | Effort | Depends on | Status |
|---|---|---|---|---|
| [001](001-scan-robustness-tests.md) | Scan tests for resized, tilted and surrounded images | M | — | DONE |
| [002](002-detect-grid-on-shrunk-copy.md) | Find the grid on a shrunk copy so large photos work | S | 001 | DONE |
| [003](003-pick-grid-by-line-pattern.md) | Pick the grid by its line pattern, not by size | M | 001, 002 | TODO |
| [004](004-bounded-fast-solver.md) | Fast solver with a step limit | M | — | TODO |
| [005](005-reject-multiple-solutions.md) | Reject puzzles with more than one solution | S | 004 | TODO |

Two independent chains:

```
001 ──> 002 ──> 003
004 ──> 005
```

Running them in number order is safe. 004–005 can also run before or alongside 001–003; they touch
`solve()` while 002 touches `scan()` in the same route file, so if run in parallel, merge carefully.

Test counts after each plan, in number order: 45 passed + 5 xfailed → 47 + 3 xfailed → 50 → 54 → 56.

Executors: update the Status column (TODO → IN PROGRESS → DONE / BLOCKED with a one-line reason).

## Findings not planned yet

From the same audit, ranked lower:

- Model accepts non-digits with high confidence (grid corners read as 5; 204 of 500 random scribbles accepted). Needs a "not a digit" class. Do after 001.
- Printed-digit test accuracy is inflated: other styles of the same font appear in training (`train_cnn.py`, `index % 10` split).
- No upload size limit (`MAX_CONTENT_LENGTH` unset); dev server listens on 0.0.0.0.
- Tests fail to import when run from the repo root; no CI.
- `torch`/`torchvision` unpinned; test and runtime dependencies mixed.
- Empty placeholder files (`backend/app/config.py`, `backend/app/models/sudoku_board.py`).
- 404/405 responses are HTML, not the JSON error format.

## Considered and rejected

- Model weights (`digit_model.pth`, 1.7 MB) committed to git: small and intentional, so the app runs without training.
- Debug images at the repo root: untracked and ignored by `.gitignore`.
- A deduction step (hidden singles) in the solver: tried during planning, introduced wrong answers, and the step limit already bounds run time. Not worth the risk for a weak executor.
