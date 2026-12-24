"use strict";

// A four second opening: the title spreads, a window opens, sheets fly past,
// and the last one lands on the real puzzle. Any tap, key or scroll skips it.
(() => {
    let seen = false;
    try {
        seen = sessionStorage.getItem("intro") === "seen";
        sessionStorage.setItem("intro", "seen");
    } catch {
        // Storage can be blocked; the intro then plays on every load
    }
    if (seen || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const overlay = document.createElement("div");
    overlay.id = "intro";
    const timers = [];

    function end() {
        if (!overlay.isConnected) return;
        timers.forEach(clearTimeout);
        overlay.remove();
        document.removeEventListener("keydown", skip, true);
        window.removeEventListener("resize", end);
    }

    function skip(event) {
        event.preventDefault();
        end();
    }

    function element(tag, className, text = "") {
        const node = document.createElement(tag);
        node.className = className;
        node.textContent = text;
        return node;
    }

    function miniGrid(digit, marked = () => false) {
        const mini = element("div", "intro-grid");
        for (let i = 0; i < 81; i++) {
            mini.append(element("b", marked(i) ? "marked" : "", digit(i) || ""));
        }
        return mini;
    }

    function sheets(size) {
        const filled = (i) => SAMPLE[Math.floor(i / 9)][i % 9];
        const solved = (i) => ((Math.floor(i / 9) * 3 + Math.floor(i / 27) + i % 9) % 9) + 1;

        const nine = element("div", "intro-sheet yellow", "9");
        nine.style.fontSize = `${size * 0.95}px`;
        const half = element("div", "intro-sheet");
        half.append(miniGrid(filled));
        const count = element("div", "intro-sheet", "81 SQUARES");
        count.style.fontSize = `${size * 0.3}px`;
        const wall = element("div", "intro-sheet yellow", "483921657 ".repeat(14));
        wall.style.fontSize = `${size * 0.14}px`;
        // Last, so it lands on top of the real puzzle
        const landing = element("div", "intro-sheet");
        landing.append(miniGrid(solved, (i) => !filled(i)));
        [half, landing].forEach((s) => { s.style.fontSize = `${size * 0.06}px`; });
        return [nine, half, count, wall, landing];
    }

    async function play() {
        const words = element("div", "intro-words");
        ["SUDOKU", "SOLVED"].forEach((word) => {
            const line = element("div", "");
            [...word].forEach((letter) => line.append(element("span", "", letter)));
            words.append(line);
        });
        const hole = element("div", "intro-window");
        const button = element("button", "skip secondary", "Skip intro");
        button.type = "button";
        overlay.append(words, hole, button);
        document.body.append(overlay);

        overlay.addEventListener("click", end);
        overlay.addEventListener("wheel", skip, { passive: false });
        overlay.addEventListener("touchmove", skip, { passive: false });
        document.addEventListener("keydown", skip, true);
        window.addEventListener("resize", end);
        // In case an animation never finishes
        timers.push(setTimeout(end, 5000));

        // 0 to 0.9 s: the letters spread apart around the window
        words.querySelectorAll("div").forEach((line) => {
            [...line.children].forEach((letter, i) => letter.animate([
                { transform: `translateX(${(2.5 - i) * 0.32}em) scaleY(1.3)`, opacity: 0 },
                { opacity: 1, offset: 0.3 },
                { transform: "none", opacity: 1 },
            ], { duration: 900, easing: "cubic-bezier(.2,.8,.2,1)", fill: "both" }));
        });
        hole.animate([{ transform: "scale(0)" }, { transform: "scale(1)" }],
            { duration: 500, delay: 300, fill: "both", easing: "ease-out" });

        // 0.9 to 1.6 s: the window grows until it fills the screen
        const cover = (Math.max(innerWidth, innerHeight) / Math.min(innerWidth, innerHeight)) * 11;
        hole.animate([{ transform: "scale(1)" }, { transform: `scale(${cover})` }],
            { duration: 700, delay: 900, fill: "forwards", easing: "cubic-bezier(.7,0,.3,1)" });

        // Where the real puzzle is, once the title font has set the layout
        await document.fonts.ready;
        if (!overlay.isConnected) return;
        const target = document.getElementById("sheet").getBoundingClientRect();
        const all = sheets(target.width);
        all.forEach((s) => {
            Object.assign(s.style, {
                left: `${target.left}px`,
                top: `${target.top}px`,
                width: `${target.width}px`,
                height: `${target.height}px`,
            });
        });
        button.before(...all);

        // 1.6 to 3.2 s: fly past; 3.2 to 3.7 s: fall into a row
        const vw = innerWidth;
        const vh = innerHeight;
        // Start [x, y, z], passing [x, y, z, rotateX, rotateY, rotateZ], place in the row
        const paths = [
            [[-0.5, -0.2, -2600], [-0.35, -0.12, 350, 12, 38, -14], -2],
            [[0.5, 0.3, -3200], [0.38, 0.14, 250, -18, -34, 10], -1],
            [[-0.1, 0.5, -3800], [-0.2, 0.22, 420, 34, 16, 18], 1],
            [[0.3, -0.5, -4400], [0.24, -0.2, 300, -30, -20, -16], 2],
            [[0, 0, -5000], [0.02, 0.03, 200, 22, -26, 8], 0],
        ];
        all.forEach((s, i) => {
            const [[x0, y0, z0], [x, y, z, rx, ry, rz], place] = paths[i];
            s.animate([
                { transform: `translate3d(${x0 * vw}px, ${y0 * vh}px, ${z0}px) rotateX(0deg) rotateY(0deg) rotateZ(0deg)`, opacity: 0 },
                { opacity: 1, offset: 0.15 },
                { transform: `translate3d(${x * vw}px, ${y * vh}px, ${z}px) rotateX(${rx}deg) rotateY(${ry}deg) rotateZ(${rz}deg)`, opacity: 1, offset: 0.6 },
                { transform: `translate3d(${place * target.width * 1.08}px, 0px, 0px) rotateX(0deg) rotateY(0deg) rotateZ(0deg)`, opacity: 1 },
            ], { duration: 2100, delay: Math.max(0, 1500 - document.timeline.currentTime + started), fill: "both", easing: "ease-in-out" });
        });
        // The window gives way to black behind the sheets. The letters go
        // first, before the window turns the screen as white as they are.
        [[words, 1000], [hole, 1550]].forEach(([node, at]) => node.animate([{ opacity: 1 }, { opacity: 0 }],
            { duration: 300, delay: Math.max(0, at - document.timeline.currentTime + started), fill: "forwards" }));

        // 3.7 to 4 s: reveal the page, with the last sheet sitting on the puzzle
        timers.push(setTimeout(() => {
            overlay.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, fill: "forwards" });
            timers.push(setTimeout(end, 300));
        }, 3700 - (document.timeline.currentTime - started)));
    }

    const started = document.timeline.currentTime;
    play().catch(end);
})();
