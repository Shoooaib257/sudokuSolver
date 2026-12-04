"""
The grid must be located and read when the sample is resized, tilted or has
something around it. One missed digit is tolerated; a wrong or invented one
is not, because that means the wrong area was read.
"""
import io
import json
import os

import cv2
import pytest

from app.services.digit_model import MODEL_PATH
from main import create_app

from .scan_variants import VARIANTS

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="digit model not trained")

# Remove a name from here when its failure is fixed (strict xfail forces this)
LARGE_IMAGE = "plan 002: grid detection fails on large images"
SURROUNDINGS = "plan 003: the outermost shape is taken as the grid"
KNOWN_FAILURES = {
    "side_1800": LARGE_IMAGE,
    "side_2700": LARGE_IMAGE,
    "page_frame": SURROUNDINGS,
    "grey_desk": SURROUNDINGS,
    "grey_desk_large": SURROUNDINGS,
}


def case(name):
    marks = []
    if name in KNOWN_FAILURES:
        marks.append(pytest.mark.xfail(reason=KNOWN_FAILURES[name], strict=True))
    return pytest.param(name, marks=marks)


@pytest.mark.parametrize("name", [case(name) for name in VARIANTS])
def test_scan_variant(name):
    sample = cv2.imread(os.path.join(DATA_DIR, "sample_sudoku.jpg"))
    with open(os.path.join(DATA_DIR, "sample_sudoku.json")) as f:
        expected = json.load(f)["board"]
    _, png = cv2.imencode(".png", VARIANTS[name](sample))

    response = create_app().test_client().post(
        "/api/sudoku/scan", data={"image": (io.BytesIO(png.tobytes()), "variant.png")}
    )

    assert response.status_code == 200, response.get_json()
    board = response.get_json()["board"]
    cells = [(expected[r][c], board[r][c]) for r in range(9) for c in range(9)]
    wrong_or_invented = [(want, got) for want, got in cells if got not in (0, want)]
    missed = [(want, got) for want, got in cells if want != 0 and got == 0]
    assert not wrong_or_invented
    assert len(missed) <= 1
