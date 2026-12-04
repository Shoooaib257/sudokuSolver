from typing import Any, Dict, List

def is_valid_sudoku_board(board: Any) -> bool:
    """
    Validate that the input is a 9x9 grid with integer values 0-9.
    This checks shape and types only; use find_conflicts for Sudoku rules.
    """
    if not isinstance(board, list) or len(board) != 9:
        return False

    for row in board:
        if not isinstance(row, list) or len(row) != 9:
            return False
        for val in row:
            # type() rather than isinstance(), so True/False are rejected
            if type(val) is not int or not (0 <= val <= 9):
                return False

    return True


def find_conflicts(board: List[List[int]]) -> List[Dict[str, int]]:
    """
    Return every given that shares its digit with another given in the same
    row, column or 3x3 box, as {"row", "col", "value"} with 0-indexed cells.
    """
    givens = [
        (r, c, board[r][c])
        for r in range(9)
        for c in range(9)
        if board[r][c] != 0
    ]

    conflicts = []
    for r, c, value in givens:
        for other_r, other_c, other_value in givens:
            if (other_r, other_c) == (r, c) or other_value != value:
                continue
            same_box = (other_r // 3, other_c // 3) == (r // 3, c // 3)
            if other_r == r or other_c == c or same_box:
                conflicts.append({"row": r, "col": c, "value": value})
                break

    return conflicts
