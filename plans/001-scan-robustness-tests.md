# 001 — Add scan tests for resized, tilted and surrounded images

- **Status:** TODO
- **Written against:** commit `480deb7` (branch `fix/scan-accuracy-and-validation`)
- **Effort:** M · **Risk:** low (tests only, no production code changes)
- **Depends on:** nothing. **Blocks:** 002, 003 (they remove entries this plan adds).

## Why

`POST /api/sudoku/scan` reads a Sudoku grid out of an uploaded photo. The only scan test,
`backend/tests/test_scan_sample.py`, uses one clean 225x225 image that is nothing but the grid.
Copies of that image that are larger, or that have a border or background around the grid,
currently come back with **200 OK and a wrong board** (up to 50 of 81 cells wrong). No test
catches this.

This plan adds a test that scans 14 altered copies of the sample. The 5 that fail today are marked
as *expected failures* (`xfail`), so the suite stays green. Plans 002 and 003 fix the failures and
remove those marks.

## Setup

All commands run from the `backend/` folder with the repo's virtualenv:

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```

If `venv/` does not exist at the repo root, create it first from the repo root
(`python3 -m venv venv && venv/bin/pip install -r requirements.txt`). Python 3.14 was used.

**Baseline before you start:** `36 passed`. If you get a different number, STOP and report it.

## Scope

- **Create:** `backend/tests/scan_variants.py`, `backend/tests/test_scan_variants.py`
- **Do not touch:** anything under `backend/app/`, `data/`, or the existing test files.

## Conventions to match

Tests use plain pytest functions, the Flask test client from `main.create_app()`, and skip when
the model file is absent. Exemplar: `backend/tests/test_scan_sample.py` (whole file):

```python
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="digit model not trained")


def test_scan_sample_image():
    with open(os.path.join(DATA_DIR, "sample_sudoku.json")) as f:
        expected = json.load(f)

    client = create_app().test_client()
    with open(os.path.join(DATA_DIR, expected["image"]), "rb") as image:
        response = client.post("/api/sudoku/scan", data={"image": (image, expected["image"])})
```

`data/sample_sudoku.json` holds `{"image": "sample_sudoku.jpg", "board": [9 rows of 9 ints]}`.
Shared test data lives in plain modules next to the tests, imported relatively
(see `backend/tests/boards.py`, used as `from .boards import PUZZLE`).

## Steps

### 1. Create `backend/tests/scan_variants.py` with exactly this content

```python
"""Altered copies of the labelled sample, standing in for real-world photos."""
import cv2
import numpy as np

WHITE = (255, 255, 255)


def pad(img, size, value=WHITE):
    return cv2.copyMakeBorder(img, size, size, size, size, cv2.BORDER_CONSTANT, value=value)


def resize(img, side):
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC)


def rotate(img, degrees):
    img = pad(img, 160)  # enough room that no corner of the grid is clipped
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    return cv2.warpAffine(img, matrix, (width, height), borderValue=WHITE)


def perspective(img):
    img = pad(img, 80)
    height, width = img.shape[:2]
    source = np.float32([[80, 80], [width - 80, 80], [width - 80, height - 80], [80, height - 80]])
    target = source + np.float32([[40, 20], [-30, 0], [10, -10], [-15, 10]])
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(img, matrix, (width, height), borderValue=WHITE)


def page_frame(img):
    img = pad(img, 60)
    cv2.rectangle(img, (10, 10), (img.shape[1] - 11, img.shape[0] - 11), (0, 0, 0), 4)
    return img


def grey_desk(img):
    return pad(pad(img, 30), 80, (110, 110, 110))


def uneven_light(img):
    light = np.linspace(0.35, 1.0, img.shape[1])[None, :, None]
    return (img * light).astype(np.uint8)


VARIANTS = {
    "original": lambda img: img,
    "white_margin": lambda img: pad(img, 40),
    "side_450": lambda img: resize(img, 450),
    "side_900": lambda img: resize(img, 900),
    "side_1800": lambda img: resize(img, 1800),
    "side_2700": lambda img: resize(img, 2700),
    "rotated_5": lambda img: rotate(resize(img, 900), 5),
    "rotated_15": lambda img: rotate(resize(img, 900), 15),
    "rotated_minus_15": lambda img: rotate(resize(img, 900), -15),
    "perspective": lambda img: perspective(resize(img, 900)),
    "page_frame": lambda img: page_frame(resize(img, 900)),
    "grey_desk": lambda img: grey_desk(resize(img, 900)),
    "grey_desk_large": lambda img: grey_desk(resize(img, 2400)),
    "uneven_light": lambda img: uneven_light(resize(img, 900)),
}
```

Verify: `../venv/bin/python -c "from tests.scan_variants import VARIANTS; print(len(VARIANTS))"` prints `14`.

### 2. Create `backend/tests/test_scan_variants.py` with exactly this content

```python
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
```

`strict=True` matters: when plan 002 or 003 fixes a case, its xfail turns into an error
("XPASS(strict)"), forcing that plan to delete the entry instead of leaving a stale mark.

### 3. Run the suite

```bash
cd backend && ../venv/bin/python -m pytest tests -q -rxX
```

Expected (timings vary):

```
45 passed, 5 xfailed
XFAIL tests/test_scan_variants.py::test_scan_variant[side_1800] - plan 002: ...
XFAIL tests/test_scan_variants.py::test_scan_variant[side_2700] - plan 002: ...
XFAIL tests/test_scan_variants.py::test_scan_variant[page_frame] - plan 003: ...
XFAIL tests/test_scan_variants.py::test_scan_variant[grey_desk] - plan 003: ...
XFAIL tests/test_scan_variants.py::test_scan_variant[grey_desk_large] - plan 003: ...
```

## Done criteria

- [ ] `cd backend && ../venv/bin/python -m pytest tests -q` ends with `45 passed, 5 xfailed`.
- [ ] `git status --short` lists only the two new files under `backend/tests/` (plus `plans/README.md` if you updated the status).
- [ ] `git diff --stat` for tracked files is empty.

## Escape hatches

- If a variant **not** in `KNOWN_FAILURES` fails (for example `rotated_15`), STOP and report the
  failing name and assertion output. Do not add it to `KNOWN_FAILURES` and do not loosen the
  assertions — the expected results above were measured on commit `480deb7`, so a difference means
  the code or model changed.
- If an xfail case passes (`XPASS(strict)`), STOP and report: something already fixed it.

## Maintenance

- Plans 002 and 003 each delete their entries (and the unused reason constant) from
  `KNOWN_FAILURES`. When the dict is empty, leave `KNOWN_FAILURES = {}` in place for future cases.
- These are synthetic variants of one image. They catch the grid-finding failures found so far but
  are not a substitute for labelled real photos; when real photos are added, give them their own
  labelled JSON next to `data/sample_sudoku.json`.
- Variants run in ~1 s total. Keep new ones under ~3000 px so the suite stays fast.
