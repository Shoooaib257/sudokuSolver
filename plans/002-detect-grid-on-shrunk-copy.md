# 002 — Find the grid on a shrunk copy so large photos work

- **Status:** TODO
- **Written against:** commit `480deb7`, plus plan 001 applied
- **Effort:** S · **Risk:** low
- **Depends on:** 001 (its test file is how you check this). **Blocks:** 003 (003 rewrites the function this plan adds).

## Why

Phone photos are often 3000+ px wide. Grid detection blurs and thresholds the whole image with
fixed windows a few pixels wide (`GaussianBlur((5, 5))`, `adaptiveThreshold(..., 11, 2)`). On a
large image, thick grid lines are wider than those windows, so their centres come out hollow. The
outline then has too many corners (1800 px: `ScanError "Could not find the grid's 4 corners, found 5"`)
or a small wrong shape is chosen (2700 px: 25 of 81 cells wrong, still 200 OK).

The fix: find the grid on a copy shrunk to at most 900 px, scale the 4 corners back up, and
straighten the **full-size** image with them. Reading digits from the full-size image needs no
change — that already works (tested in the scratch run that produced this plan).

This also tidies the scan route: it decodes the upload once instead of twice.

## Setup

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```

(Create `venv/` at the repo root with `python3 -m venv venv && venv/bin/pip install -r requirements.txt` if missing.)

**Baseline:** `45 passed, 5 xfailed` (plan 001 applied). If not, STOP: plan 001 is missing or failed.

## Scope

- **Modify:** `backend/app/services/image_processor.py`, `backend/app/routes/sudoku_routes.py`,
  `backend/debug_scan.py`, `backend/tests/test_routes.py` (one line), `backend/tests/test_scan_variants.py`
- **Do not touch:** `find_largest_contour`, `get_corners`, `order_points`, `warp_perspective`,
  `split_cells`, `clean_cell`, `extract_board` (beyond what is listed), `ocr.py`, `train_cnn.py`
  (it imports `clean_cell`, which stays), the model file.

## Current code

`backend/app/services/image_processor.py` lines 9–43:

```python
# Side of the straightened grid in pixels. A multiple of 9, so cells don't drift,
# and large enough (50 px per cell) for thin strokes to survive clean_cell.
WARPED_SIZE = 450


class ScanError(ValueError):
    """The uploaded image can't be read as a Sudoku grid."""


def preprocess_image(file):
    # Convert uploaded file to OpenCV image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    # imdecode raises on an empty buffer instead of returning None
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR) if file_bytes.size else None

    if img is None:
        raise ScanError("Invalid image")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold (important for varying lighting)
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    return thresh
```

`backend/app/routes/sudoku_routes.py`, the imports (lines 1–9) and the try block in `scan()` (lines 64–77):

```python
import logging

import cv2
import numpy as np
from flask import Blueprint, request, jsonify

from app.services.solver import solve_sudoku
from app.services.image_processor import ScanError, preprocess_image, find_largest_contour, get_corners, warp_perspective, split_cells, extract_board
from app.utils.helpers import is_valid_sudoku_board, find_conflicts
...
    try:
        # Pipeline: Preprocess -> Find Grid -> Warp -> Split -> Extract
        thresh = preprocess_image(file)
        contour = find_largest_contour(thresh)
        corners = get_corners(contour)

        # preprocess_image consumed the stream; re-read the colour original
        file.seek(0)
        file_bytes = np.frombuffer(file.read(), np.uint8)
        original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        warped = warp_perspective(original, corners)
        cells = split_cells(warped)
        board = extract_board(cells)
```

## Steps

### 1. `image_processor.py`: split `preprocess_image` and add `find_grid_corners`

Add a constant right after `WARPED_SIZE = 450` (keep one blank line before `class ScanError`):

```python
# Grid detection runs on a copy whose longer side is at most this
DETECTION_MAX_SIDE = 900
```

Replace the whole `preprocess_image` function (shown above) with these three functions:

```python
def decode_image(file):
    """Read an uploaded file into a colour OpenCV image."""
    file_bytes = np.frombuffer(file.read(), np.uint8)
    # imdecode raises on an empty buffer instead of returning None
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR) if file_bytes.size else None

    if img is None:
        raise ScanError("Invalid image")

    return img


def threshold(img):
    """Binary image with lines and digits white on black."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold (important for varying lighting)
    return cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )


def find_grid_corners(img):
    """Return the grid's 4 corners, in the coordinates of the full-size image."""
    # The blur and threshold windows are a few pixels wide, so on a large image
    # thick lines turn hollow. Detect on a shrunk copy instead.
    scale = min(1.0, DETECTION_MAX_SIDE / max(img.shape[:2]))
    small = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    corners = get_corners(find_largest_contour(threshold(small)))

    return (corners / scale).astype(np.float32)
```

`find_grid_corners` calls `find_largest_contour` and `get_corners`, which are defined later in the
file; that is fine in Python. `warp_perspective` already accepts float corners (it calls
`order_points`, which reshapes to 4x2 float32).

### 2. `sudoku_routes.py`: use the new functions

- Delete the two lines `import cv2` and `import numpy as np` (nothing else in the file uses them).
- Change the image_processor import to:
  ```python
  from app.services.image_processor import ScanError, decode_image, find_grid_corners, warp_perspective, split_cells, extract_board
  ```
- In `scan()`, replace everything from `# Pipeline: Preprocess` down to and including the
  `original = cv2.imdecode(...)` line with:
  ```python
        # Pipeline: Decode -> Find Grid -> Warp -> Split -> Extract
        original = decode_image(file)
        corners = find_grid_corners(original)

  ```
  The next line must remain `warped = warp_perspective(original, corners)`. Leave the rest of
  `scan()` (the empty-board check and both `except` blocks) unchanged.

### 3. `backend/tests/test_routes.py`: follow the rename

In `test_scan_hides_internal_errors`, change
`monkeypatch.setattr(sudoku_routes, "preprocess_image", fail)` to
`monkeypatch.setattr(sudoku_routes, "decode_image", fail)`. Nothing else in that file changes.

### 4. `backend/debug_scan.py`: follow the rename

- Add `import numpy as np` on the line after `import cv2`.
- In the `from app.services.image_processor import (...)` list, replace `find_largest_contour`,
  `get_corners` and `preprocess_image` with `decode_image` and `find_grid_corners`, keeping the list
  alphabetical: `clean_cell, decode_image, extract_board, find_grid_corners, split_cells, warp_perspective`.
- Replace
  ```python
      with open(args.image, "rb") as f:
          thresh = preprocess_image(f)

      original = cv2.imread(args.image)
      contour = find_largest_contour(thresh)
      warped = warp_perspective(original, get_corners(contour))
  ```
  with
  ```python
      with open(args.image, "rb") as f:
          original = decode_image(f)

      corners = find_grid_corners(original)
      warped = warp_perspective(original, corners)
  ```
- In the `--debug` block, replace the two lines that build `outlined` and loop over
  `("thresh", thresh), ("contour", outlined), ("warped", warped)` with:
  ```python
          outlined = cv2.polylines(original.copy(), [corners.astype(np.int32)], True, (0, 255, 0), 3)
          for name, img in (("corners", outlined), ("warped", warped)):
  ```
  (keep the `cv2.imwrite(...)` line inside that loop unchanged).

### 5. `backend/tests/test_scan_variants.py`: remove the fixed cases

Delete the `LARGE_IMAGE = ...` line and the two `"side_1800": LARGE_IMAGE,` / `"side_2700": LARGE_IMAGE,`
entries. Leave `SURROUNDINGS` and its three entries (plan 003 removes those).

### 6. Verify

```bash
cd backend && ../venv/bin/python -m pytest tests -q -rxX
```
Expected: `47 passed, 3 xfailed` (the 3 xfails all say `plan 003`).

```bash
cd backend && ../venv/bin/python debug_scan.py ../data/sample_sudoku.jpg --debug
```
Expected: a line `Debug images saved to ...`, then 9 rows, the first two being
`[0, 3, 0, 0, 0, 0, 0, 4, 0]` and `[5, 4, 0, 0, 7, 1, 0, 2, 0]`.

```bash
grep -rn "preprocess_image" backend
```
Expected: no output.

## Done criteria

- [ ] `pytest tests -q` → `47 passed, 3 xfailed`.
- [ ] `grep -rn "preprocess_image\|file.seek" backend` → no output.
- [ ] `grep -n "^import cv2\|^import numpy" backend/app/routes/sudoku_routes.py` → no output.
- [ ] `git diff --stat` touches only the five files listed in Scope.

## Escape hatches

- If `side_1800` or `side_2700` still fail after step 1, STOP and report the assertion output. Do not
  change `DETECTION_MAX_SIDE` or `WARPED_SIZE` to make them pass.
- If any previously passing test fails, STOP and report it.

## Maintenance

- `threshold()` is reused by plan 003 to score grid candidates; keep its signature `threshold(img)`.
- 900 px was chosen by measurement: 700–1200 all worked on the variants; 900 keeps detection fast.
  Re-measure with `tests/test_scan_variants.py` if you change it.
- README's "Tests" section mentions `debug_scan.py --debug`; its saved file names change from
  `thresh.png`/`contour.png` to `corners.png`. The README does not list file names, so no edit is needed.
