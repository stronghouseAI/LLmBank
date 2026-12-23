// The avatar: a flat matrix of pixels whose colour and ripples follow the engine.
"use strict";

const COLUMNS = 24;
const ROWS = 24;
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
const HOLES = 16; // square patches of pure black, always moving somewhere else
const HOLE_MAX_CELLS = 5;
const FLICKER = 0.45; // how far a pixel may stray from its wave, 0..1

let holes = [];

// A patch of black at a random place, with its own size and short life.
function newHole(now) {
  const size = 1 + Math.floor(Math.random() * HOLE_MAX_CELLS);
  return {
    x: Math.floor(Math.random() * (COLUMNS - size + 1)),
    y: Math.floor(Math.random() * (ROWS - size + 1)),
    size,
    until: now + 0.3 + Math.random() * 1.8,
  };
}

function inHole(x, y) {
  return holes.some((h) => x >= h.x && x < h.x + h.size && y >= h.y && y < h.y + h.size);
}

// A repeatable 0..1 "dice roll" for a cell at a moment.
function noise(x, y, step) {
  const value = Math.sin(x * 127.1 + y * 311.7 + step * 74.7) * 43758.5453;
  return value - Math.floor(value);
}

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

function drawMatrix(canvas, mood, time) {
  const ctx = canvas.getContext("2d");
  const look = MOODS[mood];
  const now = performance.now() / 1000;
  taps = taps.filter((tap) => now - tap.born < TAP_SECONDS);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // time is 0 when the phone asks for reduced motion: then the holes stay put.
  if (holes.length !== HOLES) holes = Array.from({ length: HOLES }, () => newHole(now));
  if (time) holes = holes.map((hole) => (hole.until > now ? hole : newHole(now)));
  for (let y = 0; y < ROWS; y += 1) {
    for (let x = 0; x < COLUMNS; x += 1) {
      const tap = tapLight(x, y, now);
      if (inHole(x, y) && !tap) {
        ctx.fillStyle = "#000";
        ctx.fillRect(x * CELL, y * CELL, CELL, CELL);
        continue;
      }
      // Each pixel flickers on its own beat, faster in livelier moods.
      const step = Math.floor(time * (1 + look.speed * 4) + noise(x, y, 0));
      const jitter = (noise(x, y, step) - 0.5) * 2 * FLICKER;
      const wave = waveHeight(mood, x, y, time * look.speed) + jitter;
      const height = Math.min(Math.max(wave, 0), 1) ** 2;
      const light = look.low + (look.high - look.low) * height + 30 * tap;
      ctx.fillStyle = `hsl(${look.hue + 30 * height + 60 * tap} ${look.sat}% ${light}%)`;
      ctx.fillRect(x * CELL + GAP / 2, y * CELL + GAP / 2, CELL - GAP, CELL - GAP);
    }
  }
}
