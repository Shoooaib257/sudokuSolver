"""Boards shared by the tests."""

PUZZLE = [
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

SOLUTION = [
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


def empty_board():
    return [[0] * 9 for _ in range(9)]


def unsolvable_board():
    """No conflicting givens, but cell (0, 0) has no possible digit."""
    board = empty_board()
    board[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    board[1][0] = 9
    return board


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
