// The pixel house: one 24x24 drawing whose face and windows follow the engine.
"use strict";

const HOUSE = [
  "........................",
  "................kkk.....",
  "...........kk...kbk.....",
  "..........krrk..kbk.....",
  ".........krrrrk.kbk.....",
  "........krrrrrrkkbk.....",
  ".......krrrrrrrrkbk.....",
  "......krrrrrrrrrrkk.....",
  ".....krrrrrrrrrrrrk.....",
  "....krrrrrrrrrrrrrrk....",
  "...krrrrrrrrrrrrrrrrk...",
  "..kkkkkkkkkkkkkkkkkkkk..",
  "....kwwwwwwwwwwwwwwk....",
  "....kwkkkkwwwwkkkkwk....",
  "....kwkggkwwwwkggkwk....",
  "....kwkggkwwwwkggkwk....",
  "....kwkkkkwwwwkkkkwk....",
  "....kwwwwwwwwwwwwwwk....",
  "....kwwwwkkkkkkwwwwk....",
  "....kwwwwkddddkwwwwk....",
  "....kwwwwkddddkwwwwk....",
  "..ggkkkkkkkkkkkkkkkkgg..",
  "........................",
  "........................",
];
const PAINT = { k: "#0b0a12", r: "#d9534f", w: "#e8d8b4", d: "#8a5a3b", b: "#a9684a" };
const GRASS = "#4f9d55";
const WINDOW = { ready: "#ffd75e", asleep: "#2d2a44", loading: "#ffd75e", crashed: "#ff5b5b", offline: "#1b1a28" };

function drawHouse(canvas, mood, frame) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, 24, 24);
  const dot = (x, y, colour) => { ctx.fillStyle = colour; ctx.fillRect(x, y, 1, 1); };
  HOUSE.forEach((line, y) => [...line].forEach((key, x) => {
    if (key === "g") {
      // "g" is a window pane up in the wall and grass on the ground.
      const flicker = mood === "loading" && (x < 12) === (frame % 2 === 0);
      dot(x, y, y > 20 ? GRASS : flicker ? WINDOW.asleep : WINDOW[mood]);
    } else if (key !== ".") {
      dot(x, y, PAINT[key]);
    }
  }));
  if (mood === "asleep") {
    for (const x of [7, 8, 15, 16]) dot(x, 15, PAINT.k); // closed eyes
    const z = frame % 2;
    for (const [x, y] of [[1, 2], [2, 2], [3, 2], [2, 3], [1, 4], [2, 4], [3, 4]]) dot(x + z, y - z, "#9d98b8");
  }
  if (mood === "ready") {
    for (const [x, y] of [[10, 17], [13, 17]]) dot(x, y, PAINT.k); // smile corners
    for (const x of [17, 18]) dot(x + (frame % 2), 0, "#bbb6d6"); // chimney smoke
  }
  if (mood === "crashed") {
    for (const x of [7, 15]) { dot(x, 14, PAINT.k); dot(x + 1, 15, PAINT.k); }
  }
}
