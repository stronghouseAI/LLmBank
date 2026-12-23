// The avatar: a flat matrix of pixels whose colour and ripples follow the engine.
"use strict";

const COLUMNS = 24;
const ROWS = 24;
const CELL = 12;
const EDGE_FADE_CELLS = 6; // the water dissolves into the black page

// How the sea looks in each mood. `hues` is how much of the colour wheel it drifts
// through from `hue`; `crest` is the brightest a pixel gets; `speed` sets the swell.
const MOODS = {
  offline: { hue: 230, hues: 0, sat: 8, crest: 26, speed: 0.25 },
  asleep: { hue: 0, hues: 360, sat: 55, crest: 36, speed: 0.35 },
  loading: { hue: 0, hues: 360, sat: 90, crest: 62, speed: 1.6 },
  ready: { hue: 0, hues: 360, sat: 80, crest: 60, speed: 0.7 },
  crashed: { hue: 340, hues: 40, sat: 85, crest: 50, speed: 0.5 },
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

// 0..1 height of the water at one cell: three slow swells crossing at different
// angles, so it rolls without visibly repeating. 0 is a black trough.
function seaHeight(x, y, t) {
  const swell =
    Math.sin(x * 0.33 + y * 0.17 - t * 1.3) +
    0.7 * Math.sin(y * 0.41 - x * 0.12 - t * 0.9) +
    0.5 * Math.sin((x + y) * 0.23 + Math.sin(x * 0.19 + t * 0.4) * 2 + t * 0.7);
  return Math.min(Math.max(0.5 + swell / 3.6, 0), 1);
}

// 0..1 place on the mood's colour range, changing gradually across the water and in time.
function seaColour(x, y, t) {
  const drift = x * 0.028 + y * 0.019 + 0.12 * Math.sin(y * 0.21 + t * 0.3) + t * 0.045;
  return drift - Math.floor(drift);
}

// 0 at the rim, 1 well inside, eased so no square outline shows.
function edgeFade(x, y) {
  const toEdge = Math.min(x + 0.5, y + 0.5, COLUMNS - x - 0.5, ROWS - y - 0.5);
  const inside = Math.min(toEdge / EDGE_FADE_CELLS, 1);
  return inside * inside * (3 - 2 * inside);
}

function drawMatrix(canvas, mood, time) {
  const ctx = canvas.getContext("2d");
  const look = MOODS[mood];
  const now = performance.now() / 1000;
  const t = time * look.speed * 2;
  taps = taps.filter((tap) => now - tap.born < TAP_SECONDS);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < ROWS; y += 1) {
    for (let x = 0; x < COLUMNS; x += 1) {
      const height = seaHeight(x, y, t);
      const tap = tapLight(x, y, now);
      const light = (look.crest * height ** 2.2 + 30 * tap) * edgeFade(x, y);
      const hue = look.hue + look.hues * seaColour(x, y, t) + 40 * height + 60 * tap;
      ctx.fillStyle = `hsl(${hue % 360} ${look.sat}% ${light}%)`;
      ctx.fillRect(x * CELL, y * CELL, CELL, CELL);
    }
  }
}
