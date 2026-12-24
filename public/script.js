"use strict";

const grid = document.getElementById("grid");
const photo = document.getElementById("photo");
const photoLabel = document.getElementById("photo-label");
const preview = document.getElementById("preview");
const photoFrame = document.getElementById("photo-frame");
const sheet = document.getElementById("sheet");
const wave = document.getElementById("wave");
const pad = document.getElementById("pad");
const sampleButton = document.getElementById("sample");
const hintButton = document.getElementById("hint");
const message = document.getElementById("message");
const solveButton = document.getElementById("solve");
const editButton = document.getElementById("edit");
const clearButton = document.getElementById("clear");

// Same board as data/sample_sudoku.json, which isn't deployed
const SAMPLE = [
    [0, 3, 0, 0, 0, 0, 0, 4, 0],
    [5, 4, 0, 0, 7, 1, 0, 2, 0],
    [0, 0, 0, 3, 0, 0, 0, 0, 6],
    [0, 0, 8, 0, 0, 9, 0, 0, 0],
    [3, 0, 2, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 7, 0, 0, 3],
    [0, 0, 0, 0, 0, 0, 0, 8, 9],
    [7, 8, 5, 9, 0, 0, 0, 0, 0],
    [0, 0, 0, 5, 0, 0, 0, 6, 2],
];

// The square the number pad and Hint act on: the last one focused
let selected = null;

// cells[row][col] is the <input> for that square
const cells = [];

for (let row = 0; row < 9; row++) {
    cells.push([]);
    for (let col = 0; col < 9; col++) {
        const cell = document.createElement("input");
        cell.type = "text";
        // The number pad replaces the phone keyboard, which would cover the puzzle
        cell.inputMode = "none";
        cell.autocomplete = "off";
        cell.setAttribute("aria-label", `Row ${row + 1}, column ${col + 1}`);
        // Thicker borders between the 3x3 boxes
        if (col % 3 === 2 && col < 8) cell.classList.add("box-right");
        if (row % 3 === 2 && row < 8) cell.classList.add("box-bottom");

        cell.addEventListener("input", () => onType(cell));
        cell.addEventListener("keydown", (event) => onKey(event, row, col));
        cell.addEventListener("focus", () => {
            cell.select();
            select(cell);
        });

        grid.appendChild(cell);
        cells[row].push(cell);
    }
}

const allCells = cells.flat();

for (const digit of ["1", "2", "3", "4", "5", "6", "7", "8", "9", ""]) {
    const key = document.createElement("button");
    key.type = "button";
    key.className = "secondary";
    key.textContent = digit || "Erase";
    // Keep focus on the square while tapping the pad
    key.addEventListener("pointerdown", (event) => event.preventDefault());
    key.addEventListener("click", () => {
        if (!selected) {
            showMessage("Tap a square first.");
            return;
        }
        selected.value = digit;
        onType(selected);
    });
    pad.appendChild(key);
}

const padKeys = [...pad.children];

function select(cell) {
    selected?.classList.remove("selected");
    selected = cell;
    cell.classList.add("selected");
}

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function animate(element, frames, options) {
    if (!reducedMotion.matches) element.animate(frames, options);
}

// Digits fall into their squares one after another
function dropIn(targets) {
    targets.forEach((cell, i) => animate(cell, [
        { transform: "translateY(-1.5rem) scale(1.4)", opacity: 0 },
        { transform: "none", opacity: 1 },
    ], { duration: 280, delay: i * 25, easing: "ease-out", fill: "backwards" }));
}

// A finished puzzle lifts off the page and a yellow band crosses it
function celebrate() {
    animate(sheet, [
        { transform: "none" },
        { transform: "perspective(900px) translateY(-0.75rem) rotateX(8deg) scale(1.02)" },
        { transform: "none" },
    ], { duration: 900, delay: 500, easing: "ease-in-out" });
    animate(wave, [
        { transform: "translateX(-100%)" },
        { transform: "translateX(100%)" },
    ], { duration: 900, delay: 500, easing: "ease-in-out" });
}

function onType(cell) {
    // Keep only the last digit typed, so typing over a digit replaces it
    const digit = cell.value.replace(/[^1-9]/g, "").slice(-1);
    // Any change makes a shown solution and highlights out of date
    removeSolution();
    resetMarks();
    cell.classList.remove("scanned", "hinted");
    cell.value = digit;
    showMessage("");
    if (digit) checkIfFull();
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
            // Flip in as a wave from the centre
            animate(cell, [
                { transform: "rotateX(90deg)", opacity: 0 },
                { transform: "none", opacity: 1 },
            ], { duration: 320, delay: Math.hypot(r - 4, c - 4) * 90, fill: "backwards" });
        }
    }));
    editButton.hidden = false;
}

function setBusy(busy) {
    [solveButton, editButton, clearButton, sampleButton, hintButton, photo, ...padKeys].forEach((el) => { el.disabled = busy; });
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
        cell.className = cell.className.replace(/\b(scanned|solved|example|conflict|hinted)\b/g, "").trim();
    });
    editButton.hidden = true;
}

async function scan() {
    const file = photo.files[0];
    if (!file) return;

    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    photoFrame.hidden = false;
    photoFrame.classList.add("reading");
    clearGrid();
    showMessage("Reading the photo…");
    // Also covers the time spent shrinking the photo
    setBusy(true);

    const form = new FormData();
    form.append("image", await shrinkPhoto(file), "photo.jpg");
    // Lets the same file be chosen again
    photo.value = "";

    const { ok, body } = await post("/api/sudoku/scan", { body: form });
    photoFrame.classList.remove("reading");
    if (!ok) {
        showMessage(body.message, "error");
        return;
    }

    const filled = fillGivens(body.board);
    filled.forEach((cell) => cell.classList.add("scanned"));
    sheet.scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
    showMessage("Check the digits against your photo, fix any mistakes, then press Solve.");
}

// Write a board's digits into an empty grid. Returns the squares filled.
function fillGivens(board) {
    const filled = [];
    board.forEach((row, r) => row.forEach((digit, c) => {
        if (digit) {
            cells[r][c].value = digit;
            filled.push(cells[r][c]);
        }
    }));
    dropIn(filled);
    return filled;
}

function requestSolution() {
    return post("/api/sudoku/solve", {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ board: readBoard() }),
    });
}

// Explain why the server couldn't solve the board
function showProblem(body) {
    if (!body.conflicts) {
        showMessage(body.message, "error");
        return;
    }
    body.conflicts.forEach(({ row, col }) => {
        cells[row][col].classList.add("conflict");
        animate(cells[row][col], [
            { transform: "none" },
            { transform: "translateX(-5px)" },
            { transform: "translateX(5px)" },
            { transform: "translateX(-3px)" },
            { transform: "none" },
        ], { duration: 350 });
    });
    showMessage(`${body.message} Fix the cells marked in red.`, "error");
}

async function solve() {
    removeSolution();
    resetMarks();
    showMessage("Solving…");

    const { ok, body } = await requestSolution();

    if (ok) {
        fillSolution(body.solution, "solved");
        celebrate();
        showMessage("Solved.", "success");
    } else if (body.example_solution) {
        fillSolution(body.example_solution, "example");
        showMessage(`${body.message} The faded digits are only one possible answer.`, "warning");
    } else {
        showProblem(body);
    }
}

// A player who fills the last square finds out whether they got it right
async function checkIfFull() {
    if (!allCells.every((cell) => cell.value)) return;
    const { ok, body } = await requestSolution();
    if (ok) {
        celebrate();
        showMessage("You solved it!", "success");
    } else {
        showProblem(body);
    }
}

// Fill in one correct digit: the selected square if empty, else the first empty one
async function hint() {
    removeSolution();
    resetMarks();
    const target = selected && !selected.value ? selected : allCells.find((cell) => !cell.value);
    if (!target) {
        checkIfFull();
        return;
    }
    showMessage("Finding a hint…");

    const { ok, body } = await requestSolution();

    if (ok) {
        const index = allCells.indexOf(target);
        target.value = body.solution[Math.floor(index / 9)][index % 9];
        target.classList.add("hinted");
        select(target);
        dropIn([target]);
        showMessage("Here's one digit.", "success");
        checkIfFull();
    } else if (body.example_solution) {
        showMessage("There's more than one solution, so no hint is certain. Check for missing digits.", "warning");
    } else {
        showProblem(body);
    }
}

photo.addEventListener("change", scan);
solveButton.addEventListener("click", solve);
hintButton.addEventListener("click", hint);

sampleButton.addEventListener("click", () => {
    clearGrid();
    photoFrame.hidden = true;
    fillGivens(SAMPLE);
    showMessage("Here's a sample puzzle. Play it, ask for a hint, or press Solve.");
});

editButton.addEventListener("click", () => {
    removeSolution();
    showMessage("");
});

clearButton.addEventListener("click", () => {
    clearGrid();
    photoFrame.hidden = true;
    showMessage("");
});
