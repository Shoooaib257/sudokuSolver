# 003 — Pick the grid by its line pattern, not by size

- **Status:** TODO
- **Written against:** commit `480deb7`, plus plans 001 and 002 applied
- **Effort:** M · **Risk:** medium (changes which area of the photo is read)
- **Depends on:** 001, 002.

## Why

To find the puzzle, the scanner takes the **outermost** shapes in the image (`cv2.RETR_EXTERNAL`)
and keeps the largest roughly square one. Anything that surrounds the grid — a page border, the
edge of a book, a desk — is larger, so it wins. The scanner then straightens and reads the wrong
area, and `/scan` returns **200 OK with a wrong board**: on the test variants, 44–52 of 81 cells
wrong for `grey_desk` and `page_frame`.

The fix: collect every large 4-cornered shape, including ones nested inside others
(`cv2.RETR_LIST`), straighten each one, and keep the one whose dark lines sit where a 9x9 Sudoku
grid's 10 horizontal and 10 vertical lines should be. A desk edge or page border has lines only at
its outside, so it scores low.

## Setup

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```

**Baseline:** `47 passed, 3 xfailed` (plans 001 and 002 applied). If not, STOP.

## Scope

- **Modify:** `backend/app/services/image_processor.py`, `backend/tests/test_scan_variants.py`
- **Do not touch:** `decode_image`, `threshold`, `order_points`, `warp_perspective`, `split_cells`,
  `clean_cell`, `extract_board`, the route file, the model, `train_cnn.py`.

## Current code (after plan 002)

In `backend/app/services/image_processor.py`, after `threshold()`, there are three functions in
this order. You will replace all three:

```python
def find_grid_corners(img):
    """Return the grid's 4 corners, in the coordinates of the full-size image."""
    # The blur and threshold windows are a few pixels wide, so on a large image
    # thick lines turn hollow. Detect on a shrunk copy instead.
    scale = min(1.0, DETECTION_MAX_SIDE / max(img.shape[:2]))
    small = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    corners = get_corners(find_largest_contour(threshold(small)))

    return (corners / scale).astype(np.float32)

def find_largest_contour(thresh):
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    ... (keeps the largest square-ish contour, else the largest of any shape)

def get_corners(contour):
    ... (approxPolyDP at 0.02, then 0.05; raises ScanError unless 4 corners)
    return approx
```

The next function after `get_corners` is `def order_points(pts):` — keep it and everything after it.

Near the top of the file, after plan 002:

```python
WARPED_SIZE = 450

# Grid detection runs on a copy whose longer side is at most this
DETECTION_MAX_SIDE = 900
```

## Steps

### 1. Add three constants after `DETECTION_MAX_SIDE = 900`

```python
# A grid candidate must cover this fraction of the image...
MIN_GRID_AREA_FRACTION = 0.1
# ...and each of its 10 horizontal and 10 vertical lines must be at least this complete
MIN_LINE_COVERAGE = 0.5
# Only the largest candidates are scored
MAX_CANDIDATES = 12
```

Keep two blank lines between the constants and `class ScanError`.

### 2. Replace `find_grid_corners`, `find_largest_contour` and `get_corners`

Delete those three functions (from `def find_grid_corners` up to, but not including,
`def order_points`) and put these three in their place:

```python
def candidate_quads(thresh):
    """Large convex 4-cornered shapes, including ones nested inside others."""
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    quads = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_GRID_AREA_FRACTION * thresh.size:
            continue

        perimeter = cv2.arcLength(cnt, True)
        for epsilon in (0.02, 0.05):
            approx = cv2.approxPolyDP(cnt, epsilon * perimeter, True)
            if len(approx) == 4:
                break

        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(approx)

    return sorted(quads, key=cv2.contourArea, reverse=True)[:MAX_CANDIDATES]


def line_coverage(img, corners):
    """
    Straighten the candidate and measure how much of each expected Sudoku line
    is present. Returns 20 fractions: 10 horizontal and 10 vertical lines.
    """
    binary = threshold(warp_perspective(img, corners))
    cell = WARPED_SIZE // 9

    coverage = []
    for lines in (binary, binary.T):
        for k in range(10):
            pos = min(k * cell, WARPED_SIZE - 1)
            band = lines[max(pos - 5, 0):pos + 6]
            coverage.append(float((band > 0).any(axis=0).mean()))

    return coverage


def find_grid_corners(img):
    """Return the grid's 4 corners, in the coordinates of the full-size image."""
    # The blur and threshold windows are a few pixels wide, so on a large image
    # thick lines turn hollow. Detect on a shrunk copy instead.
    scale = min(1.0, DETECTION_MAX_SIDE / max(img.shape[:2]))
    small = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # A desk edge or page border is also a large 4-cornered shape, so pick the
    # candidate whose lines sit where a 9x9 grid's lines should be
    best, best_rank = None, None
    for quad in candidate_quads(threshold(small)):
        coverage = line_coverage(small, quad)
        if min(coverage) < MIN_LINE_COVERAGE:
            continue

        rank = (round(sum(coverage) / len(coverage), 2), cv2.contourArea(quad))
        if best_rank is None or rank > best_rank:
            best, best_rank = quad, rank

    if best is None:
        raise ScanError("No Sudoku grid found in the image")

    return (best / scale).astype(np.float32)
```

How it works, so you can check it:
- `candidate_quads` keeps shapes covering ≥10% of the image whose outline simplifies to 4 corners.
  `RETR_LIST` also returns the inner and outer edge of each thick line, so one grid yields a few
  near-identical candidates; that is expected.
- `line_coverage` straightens a candidate to 450x450 (via `warp_perspective`, which uses
  `WARPED_SIZE`), thresholds it, and for each expected line position (every 50 px) measures the
  fraction of the line's length that has any white pixel within ±5 px.
- The rank rounds the average to 2 decimals so near-identical candidates tie, and the larger one
  then wins (it includes the outer border line).

### 3. Remove the fixed cases from `backend/tests/test_scan_variants.py`

Delete the `SURROUNDINGS = ...` line and its three entries (`page_frame`, `grey_desk`,
`grey_desk_large`). The dict must remain, empty, with its comment:

```python
# Remove a name from here when its failure is fixed (strict xfail forces this)
KNOWN_FAILURES = {
}
```

### 4. Verify

```bash
cd backend && ../venv/bin/python -m pytest tests -q
```
Expected: `50 passed` (no xfails).

```bash
grep -n "find_largest_contour\|get_corners\|RETR_EXTERNAL" -r backend
```
Expected: no output. (`debug_scan.py` stopped using them in plan 002; `train_cnn.py` uses only `clean_cell`.)

## Done criteria

- [ ] `pytest tests -q` → `50 passed`.
- [ ] Both `test_scan_shape_without_digits` and `test_scan_image_without_grid` (in `tests/test_routes.py`) still pass — non-puzzle images must still get 400.
- [ ] The grep in step 4 prints nothing.
- [ ] `git diff --stat` touches only the two files in Scope.

## Escape hatches

- If any variant fails, or a non-grid image starts returning 200, STOP and report the failing test
  and output. Do not tune `MIN_LINE_COVERAGE`, `MIN_GRID_AREA_FRACTION` or the ±5 px band to make a
  test pass without reporting — those values were checked against all 14 variants and the
  no-grid tests together.
- If the suite gets noticeably slower (over ~5 s total), report the timing; scoring 12 candidates
  should add well under 0.1 s per scan.

## Maintenance

- **Limitation:** a grid must fill at least 10% of the photo (`MIN_GRID_AREA_FRACTION`). A tiny puzzle
  in the corner of a large newspaper page will be rejected with 400 "No Sudoku grid found". That is
  safer than reading the wrong area, but raise the limit only with a test image that needs it.
- Grids drawn without visible inner lines (some apps use shading) will fail `MIN_LINE_COVERAGE`.
- If you change `WARPED_SIZE`, `line_coverage` follows it automatically (`cell = WARPED_SIZE // 9`).
