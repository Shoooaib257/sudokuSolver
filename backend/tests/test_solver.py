import time

import pytest

from app.services.solver import SolveLimitError, iter_solutions, solve_sudoku
from app.utils.helpers import find_conflicts, is_valid_sudoku_board

from .boards import HARD_PUZZLE, HARD_UNSOLVABLE, PUZZLE, SOLUTION, empty_board, unsolvable_board


def test_solves_known_puzzle():
    assert solve_sudoku([row[:] for row in PUZZLE]) == SOLUTION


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


def test_valid_shapes():
    assert is_valid_sudoku_board(PUZZLE)
    assert is_valid_sudoku_board(empty_board())


@pytest.mark.parametrize("board", [
    None,
    "board",
    [],
    [[0] * 9 for _ in range(8)],
    [[0] * 8 for _ in range(9)],
])
def test_rejects_wrong_shape(board):
    assert not is_valid_sudoku_board(board)


@pytest.mark.parametrize("value", [-1, 10, 1.0, "1", None, True, False])
def test_rejects_bad_values(value):
    board = empty_board()
    board[4][4] = value
    assert not is_valid_sudoku_board(board)


def test_no_conflicts_in_valid_boards():
    assert find_conflicts(PUZZLE) == []
    assert find_conflicts(SOLUTION) == []
    assert find_conflicts(empty_board()) == []
    assert find_conflicts(unsolvable_board()) == []


@pytest.mark.parametrize("first, second", [
    ((0, 0), (0, 8)),  # same row
    ((0, 0), (8, 0)),  # same column
    ((0, 0), (1, 1)),  # same box
])
def test_finds_both_cells_of_a_conflict(first, second):
    board = empty_board()
    for row, col in (first, second):
        board[row][col] = 5

    assert find_conflicts(board) == [
        {"row": first[0], "col": first[1], "value": 5},
        {"row": second[0], "col": second[1], "value": 5},
    ]


def test_cell_in_several_conflicts_is_listed_once():
    board = empty_board()
    board[0][0] = board[0][5] = board[5][0] = 7

    assert len(find_conflicts(board)) == 3
