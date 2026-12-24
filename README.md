# Sudoku Solver (Image-Based)

A web app that reads a Sudoku puzzle from a photo and solves it: a Flask API plus a plain HTML, CSS and JavaScript page.

**Live demo:** https://sudoku-solver-phi-red.vercel.app

## Tech Stack
- Backend: Flask
- Image processing: OpenCV
- Digit recognition: a small CNN trained in PyTorch on printed digits (Chars74K) and handwriting (MNIST). The app runs it with NumPy, so PyTorch is only needed for training.

## Setup

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

```bash
pip install -r requirements-dev.txt
```

`requirements.txt` lists only what the app needs to run. `requirements-dev.txt` adds pytest and PyTorch, for the tests and retraining.

## Run

The server and the tests run from `backend/`.

```bash
cd backend && python main.py
```

Then open http://localhost:5000: scan a photo, correct any misread digits, and solve. You can also play: type digits or use the number pad, ask for a one-digit hint, or load the sample puzzle. A short intro plays once per visit; it's skipped if your device asks for reduced motion.

The title font is [Anton](public/fonts/OFL.txt), under the SIL Open Font License.

The server listens on port 5000. On macOS, AirPlay Receiver may already be using that port.
Set `FLASK_DEBUG=1` to turn on Flask's debugger. Leave it off on a shared network.

## Deploying to Vercel

The repo is set up for Vercel. Import it at vercel.com (**Add New → Project**) and deploy; there's nothing to configure.

- `index.py` exposes the Flask app, `public/` is served as static files, and `.python-version` selects Python 3.14.
- Vercel installs only `requirements.txt` (about 190 MB, under the 500 MB limit for Python functions).
- `vercel.json` keeps tests, sample data, plans and training code out of the deployed function.
- Requests are limited to 4.5 MB, so the page shrinks photos to 1600 px JPEGs before uploading. The API itself rejects uploads over 4 MB.
- The deployed site is public and has no rate limiting.

## API

`GET /api/health` returns the service name, version and status.

A **board** is a 9x9 list of integers: 0 is an empty cell, 1-9 are digits. Rows and columns are numbered from 0.

Scanning and solving are separate steps, so that misread digits can be corrected before solving.

### Scan an image

`POST /api/sudoku/scan` with a multipart form field named `image`.

```bash
curl -F image=@data/sample_sudoku.jpg http://localhost:5000/api/sudoku/scan
```

```json
{"status": "success", "board": [[0, 3, 0, 0, 0, 0, 0, 4, 0], "..."]}
```

### Solve a board

`POST /api/sudoku/solve` with JSON:

```json
{"board": [[5, 3, 0, 0, 7, 0, 0, 0, 0], "... 8 more rows"]}
```

Response:

```json
{"status": "success", "solution": [[5, 3, 4, 6, 7, 8, 9, 1, 2], "..."]}
```

### Errors

Every error from these two endpoints has this form:

```json
{"status": "error", "message": "..."}
```

| Status | Meaning |
|---|---|
| 400 | Bad request: invalid JSON or board shape, no file, unreadable image, or no grid or digits found |
| 422 | The board has no solution, more than one solution, or is too hard to solve within the time limit |
| 500 | Server error (details are in the server log) |

If two givens clash (same digit in a row, column or 3x3 box), the 422 response also lists them:

```json
{"status": "error", "message": "...", "conflicts": [{"row": 0, "col": 0, "value": 5}, {"row": 0, "col": 1, "value": 5}]}
```

If the puzzle has more than one solution (often a sign that the scan missed a digit), the 422 response includes one of them:

```json
{"status": "error", "message": "The puzzle has more than one solution. Check for missing digits.", "example_solution": [[...], "..."]}
```

## Tests

```bash
cd backend && python -m pytest tests -v
```

To see the intermediate images of a scan (saved to a temporary folder):

```bash
cd backend && python debug_scan.py ../data/sample_sudoku.jpg --debug
```

## Retraining the digit model

The trained weights are in `backend/app/services/digit_model.npz`, so this is only needed to change the model. Training needs `requirements-dev.txt`.

1. Download [EnglishFnt.tgz](https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/EnglishFnt.tgz) (about 50 MB, from the Chars74K dataset) into `data/chars74k/`.
2. Train. MNIST is downloaded to `data/` if it isn't there already.

```bash
cd backend && python -m app.services.train_cnn
```
