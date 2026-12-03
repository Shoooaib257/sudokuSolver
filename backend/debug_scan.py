"""
Scan an image from the command line.

Run from backend/:  python debug_scan.py ../data/sample_sudoku.jpg [--debug]
--debug saves the intermediate images to a new folder in the system temp directory.
"""
import argparse
import os
import tempfile

import cv2

from app.services.image_processor import (
    clean_cell,
    extract_board,
    find_largest_contour,
    get_corners,
    preprocess_image,
    split_cells,
    warp_perspective,
)


def main():
    parser = argparse.ArgumentParser(description="Scan a Sudoku image.")
    parser.add_argument("image")
    parser.add_argument("--debug", action="store_true", help="save intermediate images")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        thresh = preprocess_image(f)

    original = cv2.imread(args.image)
    contour = find_largest_contour(thresh)
    warped = warp_perspective(original, get_corners(contour))
    cells = split_cells(warped)

    if args.debug:
        out = tempfile.mkdtemp(prefix="sudoku_debug_")
        outlined = cv2.drawContours(original.copy(), [contour], -1, (0, 255, 0), 3)
        for name, img in (("thresh", thresh), ("contour", outlined), ("warped", warped)):
            cv2.imwrite(os.path.join(out, f"{name}.png"), img)
        for r in range(9):
            for c in range(9):
                cv2.imwrite(os.path.join(out, f"cell_{r}_{c}.png"), cells[r][c])
                cleaned = clean_cell(cells[r][c])
                if cleaned is not None:
                    cv2.imwrite(os.path.join(out, f"clean_cell_{r}_{c}.png"), cleaned)
        print(f"Debug images saved to {out}")

    for row in extract_board(cells):
        print(row)


if __name__ == "__main__":
    main()
