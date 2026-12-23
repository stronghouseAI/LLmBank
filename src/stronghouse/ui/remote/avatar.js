// The avatar: a flat matrix of pixels whose colour and ripples follow the engine.
"use strict";

const COLUMNS = 24;
const ROWS = 16;
const CELL = 12;
const GAP = 2;

// hue, saturation; how bright a pixel is at rest and on a crest; waves per second.
const MOODS = {
  offline: { hue: 250, sat: 8, low: 12, high: 24, speed: 0.15 },
  asleep: { hue: 245, sat: 45, low: 14, high: 42, speed: 0.25 },
  loading: { hue: 34, sat: 100, low: 14, high: 68, speed: 1.6 },
  ready: { hue: 165, sat: 70, low: 20, high: 62, speed: 0.6 },
  crashed: { hue: 0, sat: 85, low: 14, high: 58, speed: 0.9 },
};
const TAP_SECONDS = 1.4;
const TAP_CELLS_PER_SECOND = 18;

// Ripples started by taps and button presses: {x, y, born} in cells and seconds.
let taps = [];

function pulse(x = COLUMNS / 2, y = ROWS / 2) {
  taps.push({ x, y, born: performance.now() / 1000 });
}

// 0..1 extra light on a cell from the ripples that are still spreading.
function tapLight(x, y, now) {
  let light = 0;
  for (const tap of taps) {
    const age = now - tap.born;
    const fromRing = Math.abs(Math.hypot(x - tap.x, y - tap.y) - age * TAP_CELLS_PER_SECOND);
    if (fromRing < 2) light += (1 - fromRing / 2) * (1 - age / TAP_SECONDS);
  }
  return Math.min(light, 1);
}

// 0..1 height of the mood's own wave at one cell.
function waveHeight(mood, x, y, time) {
  const distance = Math.hypot(x - (COLUMNS - 1) / 2, y - (ROWS - 1) / 2);
  const turn = 2 * Math.PI * time;
  if (mood === "ready") {
    // Two waves crossing, so it keeps moving without repeating obviously.
    return 0.5 + 0.25 * Math.sin(distance * 0.7 - turn) + 0.25 * Math.sin(x * 0.45 + y * 0.3 + turn * 0.6);
  }
  if (mood === "crashed") {
    // Rows tear sideways.
    return 0.5 + 0.5 * Math.sin(x * 0.5 + Math.sin(y * 7 + Math.floor(time * 3)) * 3);
  }
  return 0.5 + 0.5 * Math.sin(distance * 0.9 - turn); // rings from the middle
}

// `loaded` (0..1, or null) fills the matrix from the left while a model loads.
function drawMatrix(canvas, mood, time, loaded = null) {
  const ctx = canvas.getContext("2d");
  const look = MOODS[mood];
  const now = performance.now() / 1000;
  taps = taps.filter((tap) => now - tap.born < TAP_SECONDS);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < ROWS; y += 1) {
    for (let x = 0; x < COLUMNS; x += 1) {
      const height = waveHeight(mood, x, y, time * look.speed) ** 2;
      const tap = tapLight(x, y, now);
      const waiting = mood === "loading" && loaded !== null && x >= loaded * COLUMNS;
      const light = (waiting ? look.low * 0.6 : look.low + (look.high - look.low) * height) + 30 * tap;
      ctx.fillStyle = `hsl(${look.hue + 30 * height + 60 * tap} ${look.sat}% ${light}%)`;
      ctx.fillRect(x * CELL + GAP / 2, y * CELL + GAP / 2, CELL - GAP, CELL - GAP);
    }
  }
}
