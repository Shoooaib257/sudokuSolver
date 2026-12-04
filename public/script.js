"use strict";

const grid = document.getElementById("grid");
const photo = document.getElementById("photo");
const photoLabel = document.getElementById("photo-label");
const preview = document.getElementById("preview");
const message = document.getElementById("message");
const solveButton = document.getElementById("solve");
const editButton = document.getElementById("edit");
const clearButton = document.getElementById("clear");

// cells[row][col] is the <input> for that square
const cells = [];

for (let row = 0; row < 9; row++) {
    cells.push([]);
    for (let col = 0; col < 9; col++) {
        const cell = document.createElement("input");
        cell.type = "text";
        cell.inputMode = "numeric";
        cell.autocomplete = "off";
        cell.setAttribute("aria-label", `Row ${row + 1}, column ${col + 1}`);
        // Thicker borders between the 3x3 boxes
        if (col % 3 === 2 && col < 8) cell.classList.add("box-right");
        if (row % 3 === 2 && row < 8) cell.classList.add("box-bottom");

        cell.addEventListener("input", () => onType(cell));
        cell.addEventListener("keydown", (event) => onKey(event, row, col));
        cell.addEventListener("focus", () => cell.select());

        grid.appendChild(cell);
        cells[row].push(cell);
    }
}

const allCells = cells.flat();

function onType(cell) {
    // Keep only the last digit typed, so typing over a digit replaces it
    const digit = cell.value.replace(/[^1-9]/g, "").slice(-1);
    // Any change makes a shown solution and highlights out of date
    removeSolution();
    resetMarks();
    cell.classList.remove("scanned");
    cell.value = digit;
    showMessage("");
}

function onKey(event, row, col) {
    const moves = {
        ArrowUp: [-1, 0],
        ArrowDown: [1, 0],
        ArrowLeft: [0, -1],
        ArrowRight: [0, 1],
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    cells[(row + move[0] + 9) % 9][(col + move[1] + 9) % 9].focus();
}

function readBoard() {
    return cells.map((row) => row.map((cell) => Number(cell.value) || 0));
}

function showMessage(text, kind = "info") {
    message.textContent = text;
    message.className = kind;
}

function resetMarks() {
    allCells.forEach((cell) => cell.classList.remove("conflict"));
}

// Empty the cells that were filled in by the solver, keeping the givens
function removeSolution() {
    allCells.forEach((cell) => {
        if (cell.classList.contains("solved") || cell.classList.contains("example")) {
            cell.value = "";
            cell.classList.remove("solved", "example");
        }
    });
    editButton.hidden = true;
}

function fillSolution(solution, className) {
    cells.forEach((row, r) => row.forEach((cell, c) => {
        if (!cell.value) {
            cell.value = solution[r][c];
            cell.classList.add(className);
        }
    }));
    editButton.hidden = false;
}

function setBusy(busy) {
    [solveButton, editButton, clearButton, photo].forEach((el) => { el.disabled = busy; });
    photoLabel.classList.toggle("disabled", busy);
    allCells.forEach((cell) => { cell.readOnly = busy; });
}

// POST to the API. Resolves to {ok, status, body}; body is the parsed JSON.
async function post(url, options) {
    setBusy(true);
    let response;
    try {
        response = await fetch(url, { method: "POST", ...options });
    } catch {
        return { ok: false, status: 0, body: { message: "Could not reach the server." } };
    } finally {
        setBusy(false);
    }
    try {
        return { ok: response.ok, status: response.status, body: await response.json() };
    } catch {
        // For example the hosting platform's own error page
        return { ok: false, status: response.status, body: { message: `The server returned an error (${response.status}).` } };
    }
}

// Longest side of the photo sent to the server. Scanning works on a 900 px
// copy anyway, and this keeps uploads far below the 4 MB limit.
const UPLOAD_MAX_SIDE = 1600;

// Re-encode the photo as a JPEG no larger than UPLOAD_MAX_SIDE. This also
// converts formats the server can't read, such as iPhone HEIC photos, when
// the browser can decode them. Returns the original file if it can't.
async function shrinkPhoto(file) {
    try {
        const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
        const scale = Math.min(1, UPLOAD_MAX_SIDE / Math.max(bitmap.width, bitmap.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(bitmap.width * scale);
        canvas.height = Math.round(bitmap.height * scale);
        canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        bitmap.close();
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
        return blob || file;
    } catch {
        return file;
    }
}

function clearGrid() {
    allCells.forEach((cell) => {
        cell.value = "";
        cell.className = cell.className.replace(/\b(scanned|solved|example|conflict)\b/g, "").trim();
    });
    editButton.hidden = true;
}

async function scan() {
    const file = photo.files[0];
    if (!file) return;

    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    clearGrid();
    showMessage("Reading the photo…");

    const form = new FormData();
    form.append("image", await shrinkPhoto(file), "photo.jpg");
    // Lets the same file be chosen again
    photo.value = "";

    const { ok, body } = await post("/api/sudoku/scan", { body: form });
    if (!ok) {
        showMessage(body.message, "error");
        return;
    }

    body.board.forEach((row, r) => row.forEach((digit, c) => {
        if (digit) {
            cells[r][c].value = digit;
            cells[r][c].classList.add("scanned");
        }
    }));
    showMessage("Check the digits against your photo, fix any mistakes, then press Solve.");
}

async function solve() {
    removeSolution();
    resetMarks();
    showMessage("Solving…");

    const { ok, body } = await post("/api/sudoku/solve", {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ board: readBoard() }),
    });

    if (ok) {
        fillSolution(body.solution, "solved");
        showMessage("Solved.", "success");
    } else if (body.conflicts) {
        body.conflicts.forEach(({ row, col }) => cells[row][col].classList.add("conflict"));
        showMessage(`${body.message} Fix the cells marked in red.`, "error");
    } else if (body.example_solution) {
        fillSolution(body.example_solution, "example");
        showMessage(`${body.message} The faded digits are only one possible answer.`, "warning");
    } else {
        showMessage(body.message, "error");
    }
}

photo.addEventListener("change", scan);
solveButton.addEventListener("click", solve);

editButton.addEventListener("click", () => {
    removeSolution();
    showMessage("");
});

clearButton.addEventListener("click", () => {
    clearGrid();
    preview.hidden = true;
    showMessage("");
});
