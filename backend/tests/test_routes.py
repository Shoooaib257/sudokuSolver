import io

import cv2
import numpy as np
import pytest

from app.routes import sudoku_routes
from app.services import ocr
from app.utils.helpers import find_conflicts
from main import create_app

from .boards import HARD_UNSOLVABLE, PUZZLE, SOLUTION, empty_board, unsolvable_board


@pytest.fixture
def client():
    return create_app().test_client()


def assert_error(response, status_code):
    assert response.status_code == status_code
    body = response.get_json()
    assert body["status"] == "error"
    assert body["message"]
    assert "error" not in body
    return body


def solve(client, board):
    return client.post("/api/sudoku/solve", json={"board": board})


def scan(client, data):
    return client.post("/api/sudoku/scan", data={"image": (io.BytesIO(data), "puzzle.png")})


def test_serves_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert "<title>Sudoku Solver</title>" in response.get_data(as_text=True)


@pytest.mark.parametrize("path", ["/script.js", "/intro.js", "/styles.css", "/fonts/Anton-Regular.ttf"])
def test_serves_page_assets(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert response.get_data()


def test_health(client):
    response = client.get("/api/health")

    assert response.get_json() == {"name": "Sudoku Solver API", "version": "1.0", "status": "active"}


def test_solve_success(client):
    response = solve(client, PUZZLE)

    assert response.status_code == 200
    assert response.get_json() == {"status": "success", "solution": SOLUTION}


@pytest.mark.parametrize("kwargs", [
    {"data": "not json", "content_type": "application/json"},
    {"json": {}},
    {"json": 5},
    {"json": ["board"]},
    {"json": {"board": [[1, 2, 3]]}},
])
def test_solve_bad_input(client, kwargs):
    assert_error(client.post("/api/sudoku/solve", **kwargs), 400)


def test_solve_conflicting_givens(client):
    board = empty_board()
    board[0][0] = board[0][1] = 5

    body = assert_error(solve(client, board), 422)

    assert body["conflicts"] == [
        {"row": 0, "col": 0, "value": 5},
        {"row": 0, "col": 1, "value": 5},
    ]


def test_solve_unsolvable(client):
    body = assert_error(solve(client, unsolvable_board()), 422)
    assert "conflicts" not in body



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


def test_solve_gives_up_on_hopeless_board(client):
    assert_error(solve(client, HARD_UNSOLVABLE), 422)


def test_scan_without_file(client):
    assert_error(client.post("/api/sudoku/scan"), 400)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_scan_unreadable_file(client, data):
    assert_error(scan(client, data), 400)


def test_scan_image_without_grid(client):
    _, blank = cv2.imencode(".png", np.full((200, 200, 3), 255, np.uint8))
    assert_error(scan(client, blank.tobytes()), 400)


def test_scan_shape_without_digits(client):
    image = np.full((300, 300, 3), 255, np.uint8)
    cv2.circle(image, (150, 150), 100, (0, 0, 0), -1)
    _, png = cv2.imencode(".png", image)
    assert_error(scan(client, png.tobytes()), 400)


def test_scan_hides_internal_errors(client, monkeypatch):
    def fail(file):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(sudoku_routes, "decode_image", fail)

    body = assert_error(scan(client, b"anything"), 500)

    assert "secret detail" not in body["message"]


def test_missing_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr, "_model", None)
    monkeypatch.setattr(ocr, "MODEL_PATH", str(tmp_path / "missing.npz"))

    with pytest.raises(FileNotFoundError):
        ocr.recognize_digits_parallel([(0, 0, np.zeros((28, 28), np.uint8))])
