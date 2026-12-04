import logging

import cv2
import numpy as np
from .ocr import recognize_digits_parallel

logger = logging.getLogger(__name__)

# Side of the straightened grid in pixels. A multiple of 9, so cells don't drift,
# and large enough (50 px per cell) for thin strokes to survive clean_cell.
WARPED_SIZE = 450

# Grid detection runs on a copy whose longer side is at most this
DETECTION_MAX_SIDE = 900

# A grid candidate must cover this fraction of the image...
MIN_GRID_AREA_FRACTION = 0.1
# ...and each of its 10 horizontal and 10 vertical lines must be at least this complete
MIN_LINE_COVERAGE = 0.5
# Only the largest candidates are scored
MAX_CANDIDATES = 12


class ScanError(ValueError):
    """The uploaded image can't be read as a Sudoku grid."""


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

def order_points(pts):
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect

def warp_perspective(image, corners):
    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    side = WARPED_SIZE
    dst = np.array([
        [0, 0],
        [side - 1, 0],
        [side - 1, side - 1],
        [0, side - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (side, side))

    return warped

def split_cells(warped):
    cells = []
    side = warped.shape[0]
    cell_side = side // 9

    for i in range(9):
        row = []
        for j in range(9):
            y1 = i * cell_side
            y2 = (i + 1) * cell_side
            x1 = j * cell_side
            x2 = (j + 1) * cell_side

            cell = warped[y1:y2, x1:x2]
            row.append(cell)
        cells.append(row)

    return cells

def clean_cell(cell):
    if len(cell.shape) == 3:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell

    # Binary image (White digit, Black background)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )
    
    # Remove thin lines and small noise using opening
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    h, w = thresh.shape
    # Remove borders (reduce grid lines) - margin is critical
    margin = int(min(h, w) * 0.20)
    cropped = thresh[margin:h - margin, margin:w - margin]

    # Find contours in the cropped cell
    contours, _ = cv2.findContours(cropped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    
    # Relaxed HEURISTICS:
    area = cv2.contourArea(largest)
    x, y, w_box, h_box = cv2.boundingRect(largest)
    
    if area < (h * w * 0.02):  # a thin "1" covers under 3% of the cell
        return None

    if h_box < (h * 0.25): # Relaxed from 0.3
        return None
    
    aspect_ratio = float(w_box) / h_box
    if aspect_ratio > 1.2 or aspect_ratio < 0.05: # Relaxed
        return None

    # Create a mask for the largest contour (the digit)
    mask = np.zeros_like(cropped)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    
    # Apply mask to cropped image
    digit_only = cv2.bitwise_and(cropped, mask)

    # Crop to the bounding box of the digit
    digit_img = digit_only[y:y + h_box, x:x + w_box]

    # Center the digit in a 28x28 square (MNIST style)
    # 1. Resize while maintaining aspect ratio, max 20px
    scale = 20.0 / max(w_box, h_box)
    digit_img = cv2.resize(digit_img, (int(w_box * scale), int(h_box * scale)))
    
    # 2. Place in center of 28x28
    h_new, w_new = digit_img.shape
    canvas = np.zeros((28, 28), dtype="uint8")
    y_off = (28 - h_new) // 2
    x_off = (28 - w_new) // 2
    canvas[y_off:y_off + h_new, x_off:x_off + w_new] = digit_img

    return canvas

def extract_board(cells):
    non_empty_cells = []

    for i in range(9):
        for j in range(9):
            cleaned = clean_cell(cells[i][j])
            if cleaned is not None:
                non_empty_cells.append((i, j, cleaned))

    logger.debug("Non-empty cells found: %d", len(non_empty_cells))
    # Use parallel OCR for non-empty cells
    board = recognize_digits_parallel(non_empty_cells)

    return board
