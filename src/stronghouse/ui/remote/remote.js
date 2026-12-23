// The phone remote: sign in, switch models, and an SSH terminal.
"use strict";

const $ = (selector) => document.querySelector(selector);
const KEYS = { esc: "\x1b", tab: "\t", up: "\x1b[A", down: "\x1b[B", right: "\x1b[C", left: "\x1b[D" };

let mood = "offline";
let busy = false;
let modelList = "";

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const response = await fetch(`/remote/api${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (response.status === 401 && path !== "/login") showLogin();
  if (!response.ok) throw new Error(data.detail || `Error ${response.status}`);
  return data;
}

function showLogin() {
  $("#main").hidden = true;
  $("#login").hidden = false;
  closeTerminal();
}

function showMain() {
  $("#login").hidden = true;
  $("#main").hidden = false;
}

const gb = (bytes) => `${(bytes / 1024 ** 3).toFixed(1)} GB`;

function describe(engine) {
  if (engine.state === "ready") return ["ready", `Awake: ${shortName(engine.model_path)}`];
  if (engine.state === "loading") return ["loading", `Waking up ${shortName(engine.model_path)}…`];
  if (engine.state === "crashed") return ["crashed", engine.problem || "The engine crashed. See Terminal → problems."];
  return ["asleep", "Sleeping. No model loaded."];
}

function fillModels(models) {
  const signature = JSON.stringify(models.map((m) => [m.id, m.filename]));
  if (signature === modelList) return; // rebuilding would close an open picker
  modelList = signature;
  const chosen = $("#model").value;
  $("#model").replaceChildren(...models.map((m) => new Option(`${shortName(m.filename)} (${gb(m.size_bytes)})`, m.id)));
  if (models.some((m) => String(m.id) === chosen)) $("#model").value = chosen;
}

// A turning star and filling dots, only while something is being worked on. The timer
// stops itself afterwards, so an idle screen does nothing at all.
const STARS = ["✶", "✸", "✹", "✺", "✹", "✸"];
const DOTS = 10;
let spinner = null;
let frame = 0;
function spin() {
  spinner ??= setInterval(() => {
    if (!busy && mood !== "loading") {
      clearInterval(spinner);
      spinner = null;
      $("#spin").textContent = "";
      return;
    }
    frame += 1;
    $("#spin").textContent = `${STARS[frame % STARS.length]} ${".".repeat(frame % (DOTS + 1))}`;
  }, 200);
}

async function refresh() {
  if ($("#main").hidden) return;
  let state;
  try {
    state = await api("/state");
  } catch (error) {
    mood = "offline";
    $("#mood").textContent = "Can't reach the house.";
    return;
  }
  $("#wake").hidden = state.app_running;
  $("#controls").hidden = !state.app_running;
  if (!state.app_running) {
    mood = "offline";
    $("#mood").textContent = "StronghouseAI is not running.";
    $("#machine").textContent = "";
    return;
  }
  [mood, $("#mood").textContent] = describe(state.engine);
  if (mood === "loading") spin();
  const hw = state.hardware;
  $("#machine").textContent = (hw.gpu_name ? `${hw.gpu_name}: ${gb(hw.gpu_free_bytes)} free · ` : "")
    + `RAM ${gb(hw.ram_available_bytes)} free`;
  const models = loadableModels(state.models);
  fillModels(models);
  $("#load").disabled = $("#check").disabled = busy || models.length === 0;
  if (models.length === 0) $("#notice").textContent = "No models in the vault yet. Use `shai get` in the Terminal.";
}

// Run one button's action, showing what happened and blocking double taps.
async function act(working, action) {
  if (busy) return;
  busy = true;
  spin();
  const buttons = [...document.querySelectorAll("#controls button, #wake")];
  buttons.forEach((b) => { b.disabled = true; });
  $("#notice").textContent = working;
  try {
    $("#notice").textContent = await action();
  } catch (error) {
    $("#notice").textContent = error.message;
  }
  busy = false;
  buttons.forEach((b) => { b.disabled = false; });
  await refresh();
  schedulePoll();
}

function choice() {
  const body = { model_id: Number($("#model").value), context: Number($("#ctx").value), kv_cache_type: $("#kv").value };
  if ($("#ngl").value !== "") body.n_gpu_layers = Number($("#ngl").value);
  if ($("#moe").value !== "") body.n_cpu_moe = Number($("#moe").value);
  return body;
}

const planText = (plan, forecast) =>
  `${plan.strategy} · GPU ${gb(plan.estimated_gpu_bytes)} · RAM ${gb(plan.estimated_cpu_bytes)}\n${forecast.wait} (estimate)`;

$("#load").onclick = () => act("Loading… this unloads the current model first.", async () => {
  const result = await api("/load", choice());
  return planText(result.plan, result.forecast);
});
$("#check").onclick = () => act("Working it out…", async () => {
  const result = await api("/plan", choice());
  return [planText(result.plan, result.forecast), ...result.plan.notes].join("\n");
});
$("#unload").onclick = () => act("Unloading…", async () => { await api("/unload", {}); return "Unloaded."; });
$("#bench").onclick = () => act("Testing speed…", async () =>
  `${(await api("/bench", {})).generated_tokens_per_second} tokens/s`);
$("#rescan").onclick = () => act("Rescanning…", async () => `Found ${(await api("/rescan", {})).indexed} models.`);
$("#wake").onclick = () => act("Waking the house…", async () => { await api("/wake", {}); return ""; });
$("#logout").onclick = async () => { await api("/logout", {}).catch(() => {}); showLogin(); };

$("#login").onsubmit = async (event) => {
  event.preventDefault();
  $("#login-error").textContent = "";
  try {
    await api("/login", { token: $("#token").value });
    $("#token").value = "";
    showMain();
    refresh();
  } catch (error) {
    $("#login-error").textContent = error.message;
  }
};

// ---------- terminal ----------
let term = null;
let fit = null;
let socket = null;
let ctrlDown = false;

function setCtrl(on) {
  ctrlDown = on;
  $("#ctrl").setAttribute("aria-pressed", String(on));
}

function send(message) {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

function type(data) {
  // The on-screen Ctrl applies to the next letter typed.
  if (ctrlDown && /^[a-z]$/i.test(data)) data = String.fromCharCode(data.toUpperCase().charCodeAt(0) - 64);
  if (ctrlDown) setCtrl(false);
  send({ input: data });
}

function resize() {
  if (!term || $("#term").hidden) return;
  fit.fit();
  send({ resize: [term.cols, term.rows] });
}

function closeTerminal() {
  if (socket) { socket.onclose = null; socket.close(); socket = null; }
}

// Mask the send box while the terminal is asking for a password.
function hideIfSecret() {
  const buffer = term.buffer.active;
  const line = buffer.getLine(buffer.baseY + buffer.cursorY)?.translateToString(true) ?? "";
  $("#line-text").type = /(password|passphrase).*:\s*$/i.test(line) ? "password" : "text";
}

// Phone keyboards can garble keys typed straight into a terminal; a normal text box
// is sent exactly as it reads.
$("#line").onsubmit = (event) => {
  event.preventDefault();
  send({ input: `${$("#line-text").value}\r` });
  $("#line-text").value = "";
  $("#line-text").focus();
};

function connectTerminal() {
  closeTerminal();
  term.reset();
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/remote/terminal`);
  socket.binaryType = "arraybuffer";
  socket.onopen = resize;
  socket.onmessage = (event) => term.write(new Uint8Array(event.data), hideIfSecret);
  socket.onclose = (event) => {
    if (event.code === 4401) return showLogin();
    const why = event.code === 4429 ? "too many terminals open" : "session ended";
    term.write(`\r\n[${why}. Tap reconnect.]\r\n`);
  };
}

// The terminal is by far the biggest download, so it is fetched on first use only.
let terminalCode = null;
function fetchFile(tag, attributes) {
  return new Promise((resolve, reject) => {
    const element = Object.assign(document.createElement(tag), attributes, { onload: resolve, onerror: reject });
    document.head.append(element);
  });
}
function loadTerminalCode() {
  terminalCode ??= Promise.all([
    fetchFile("link", { rel: "stylesheet", href: "vendor/xterm.css" }),
    fetchFile("script", { src: "vendor/xterm.js" }),
    fetchFile("script", { src: "vendor/addon-fit.js" }),
  ]).catch((error) => { terminalCode = null; throw error; });
  return terminalCode;
}

async function openTerminal() {
  await loadTerminalCode();
  if (!term) {
    term = new Terminal({ cursorBlink: false, fontSize: 13, fontFamily: "ui-monospace, Menlo, monospace" });
    fit = new FitAddon.FitAddon();
    term.loadAddon(fit);
    term.open($("#screen"));
    term.onData(type);
    new ResizeObserver(resize).observe($("#screen"));
  }
  if (!socket || socket.readyState > WebSocket.OPEN) connectTerminal();
  resize();
  term.focus();
}

// ---------- last answer ----------
// Terminal text is hard to select on a phone, so the latest reply is shown as plain text.
$("#answer").onclick = async () => {
  let text = "";
  let note = "";
  try {
    text = (await api("/answer")).text;
    if (!text) note = "No reply saved yet.\n\nA reply is saved when the model finishes an answer in shai chat or shai ask. "
      + "Thinking on its own is not saved. A chat opened before an update cannot save: /exit and start it again.";
  } catch (error) {
    note = error.message;
  }
  // With no reply, the message goes where the reply would be: the small note is easy to miss.
  $("#answer-text").textContent = text || note;
  $("#answer-note").textContent = text ? note : "";
  $("#answer-copy").disabled = $("#answer-save").disabled = !text;
  $("#answer-view").hidden = false;
};
$("#answer-close").onclick = () => { $("#answer-view").hidden = true; };
$("#answer-copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("#answer-text").textContent);
    $("#answer-note").textContent = "Copied.";
  } catch (error) {
    $("#answer-note").textContent = "Could not copy. Press and hold the text instead.";
  }
};
$("#answer-save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([$("#answer-text").textContent], { type: "text/markdown" }));
  link.download = `answer-${new Date().toISOString().slice(0, 19).replace(/[T:]/g, "-")}.md`;
  link.click();
  URL.revokeObjectURL(link.href);
};

function showTab(name) {
  for (const tab of ["home", "term"]) {
    $(`#${tab}`).hidden = tab !== name;
    $(`#tab-${tab}`).classList.toggle("active", tab === name);
  }
  if (name === "term") openTerminal().catch(() => { $("#screen").textContent = "Could not load the terminal."; });
  else refresh();
}

$("#tab-home").onclick = () => showTab("home");
$("#tab-term").onclick = () => showTab("term");
$("#more").onclick = () => {
  $("#extra").hidden = !$("#extra").hidden;
  $("#more").setAttribute("aria-expanded", String(!$("#extra").hidden));
};
$("#reconnect").onclick = () => (term ? connectTerminal() : openTerminal());
$("#ctrl").onclick = () => { setCtrl(!ctrlDown); term.focus(); };
document.querySelectorAll("[data-key], [data-send]").forEach((button) => {
  button.onclick = () => { type(button.dataset.send ?? KEYS[button.dataset.key]); term.focus(); };
});

// Ask again often only while a model is loading, and never when the status is not on screen.
const LOADING_POLL_MS = 3000;
const IDLE_POLL_MS = 15000;
const onScreen = () => !document.hidden && !$("#home").hidden;
let nextPoll = null;
function schedulePoll() {
  clearTimeout(nextPoll);
  nextPoll = setTimeout(poll, mood === "loading" ? LOADING_POLL_MS : IDLE_POLL_MS);
}
async function poll() {
  if (onScreen()) await refresh().catch(() => {});
  schedulePoll();
}
document.addEventListener("visibilitychange", () => { if (onScreen()) refresh(); });
schedulePoll();
api("/state").then(() => { showMain(); refresh(); }).catch(showLogin);
