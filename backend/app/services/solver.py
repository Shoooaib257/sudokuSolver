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
