import logging
from itertools import islice

from flask import Blueprint, request, jsonify

from app.services.solver import SolveLimitError, iter_solutions
from app.services.image_processor import ScanError, decode_image, find_grid_corners, warp_perspective, split_cells, extract_board
from app.utils.helpers import is_valid_sudoku_board, find_conflicts

logger = logging.getLogger(__name__)

sudoku_bp = Blueprint("sudoku", __name__)


def error(message, status_code, **extra):
    """Build the error response shared by every endpoint."""
    return jsonify({"status": "error", "message": message, **extra}), status_code


@sudoku_bp.route("/solve", methods=["POST"])
def solve():
    """
    Solves a Sudoku puzzle.
    Expects JSON: {"board": [[...], ...]}
    """
    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "board" not in data:
        return error("Invalid JSON or missing 'board' key", 400)

    board = data["board"]

    if not is_valid_sudoku_board(board):
        return error("Board must be a 9x9 grid with values 0-9", 400)

    conflicts = find_conflicts(board)
    if conflicts:
        return error("The board has conflicting givens.", 422, conflicts=conflicts)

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


@sudoku_bp.route("/scan", methods=["POST"])
def scan():
    """
    Extracts a Sudoku board from an uploaded image.
    Expects a file in the 'image' field. Does not solve the board.
    """
    if "image" not in request.files:
        return error("No image file provided", 400)

    file = request.files["image"]

    try:
        # Pipeline: Decode -> Find Grid -> Warp -> Split -> Extract
        original = decode_image(file)
        corners = find_grid_corners(original)

        warped = warp_perspective(original, corners)
        cells = split_cells(warped)
        board = extract_board(cells)

        # The grid finder accepts almost any large shape, so an empty result
        # most likely means this wasn't a puzzle
        if not any(any(row) for row in board):
            raise ScanError("No Sudoku digits found in the image")
    except ScanError as e:
        return error(str(e), 400)
    except Exception:
        logger.exception("Scan failed")
        return error("Could not scan the image because of a server error.", 500)

    return jsonify({
        "status": "success",
        "board": board
    })
