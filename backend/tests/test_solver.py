import pytest

from app.services.solver import solve_sudoku
from app.utils.helpers import find_conflicts, is_valid_sudoku_board

from .boards import PUZZLE, SOLUTION, empty_board, unsolvable_board


def test_solves_known_puzzle():
    assert solve_sudoku([row[:] for row in PUZZLE]) == SOLUTION


def test_unsolvable_board_returns_none():
    assert solve_sudoku(unsolvable_board()) is None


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
