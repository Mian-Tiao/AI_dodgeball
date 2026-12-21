import {Arena, ACTION_NAMES} from "./arena.mjs";

const $ = selector => document.querySelector(selector);
const COLORS = {human: "#8be0fb", untrained: "#b8b1eb", early: "#ffb881", mid: "#ffce83",
  best: "#75dec5", optimized: "#cbf870", "comparison-dqn": "#ffcc7c",
  "comparison-double-dqn": "#78d9b3", "comparison-ppo": "#c0aaf7"};
const LABELS = {untrained: "未訓練", early: "訓練初期", mid: "訓練中期", best: "原最佳模型", optimized: "續訓最佳",
  "comparison-dqn": "DQN", "comparison-double-dqn": "Double DQN", "comparison-ppo": "PPO"};
const ALGORITHM_MODELS = ["comparison-dqn", "comparison-double-dqn", "comparison-ppo"];
const MODE_NAMES = {human: "HUMAN PLAY", ai: "AI PLAY", duel: "VERSUS", compare: "CHECKPOINTS"};
const MODES = {
  human: "使用 WASD 或方向鍵移動，閃避場邊發射的球。",
  ai: "模型在瀏覽器讀取每一步的狀態，依 Q 值或動作機率選擇動作。",
  duel: "人類與 AI 共用相同種子及發球時間表，存活較久的一方獲勝。",
  compare: "模型以相同種子同步開局，可切換查看各模型的決策。",
};

let config, mode = "ai", phase = "ready", roundId = 0, timer, boards = [], runtime;
let dataPromise;
const sessions = new Map(), keys = new Set();
const inputKeys = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight"]);
const touchPointer = matchMedia("(pointer: coarse)");
const portrait = matchMedia("(orientation: portrait)");
const joystick = $("#joystick");
const controlActions = $(".control-actions");
const fullscreenButton = $("#fullscreen");
const seedField = $("#seed");
const stickDirections = [4, 8, 2, 7, 3, 5, 1, 6];
let stickPointer = null, stickAction = 0;

function needsLandscape() {
  return mode === "duel" && touchPointer.matches && portrait.matches;
}

function moveJoystick(event) {
  if (event.pointerId !== stickPointer) return;
  const {left, top, width, height} = joystick.getBoundingClientRect();
  const x = event.clientX - left - width / 2;
  const y = event.clientY - top - height / 2;
  const distance = Math.hypot(x, y);
  const travel = Math.min(distance, width * 0.30);
  const scale = distance ? travel / distance : 0;
  joystick.style.setProperty("--stick-x", `${x * scale}px`);
  joystick.style.setProperty("--stick-y", `${y * scale}px`);
  const sector = (Math.round(Math.atan2(y, x) / (Math.PI / 4)) + 8) % 8;
  stickAction = distance < width * 0.13 ? 0 : stickDirections[sector];
}

function releaseJoystick() {
  const pointer = stickPointer;
  stickPointer = null;
  stickAction = 0;
  joystick.style.removeProperty("--stick-x");
  joystick.style.removeProperty("--stick-y");
  joystick.classList.remove("held");
  if (pointer !== null && joystick.hasPointerCapture(pointer)) joystick.releasePointerCapture(pointer);
}

function syncTouchLayout() {
  const humanPlay = mode === "human" || mode === "duel";
  const touchPlay = touchPointer.matches && humanPlay;
  const blocked = needsLandscape();
  const showJoystick = touchPlay && !blocked;
  const focused = document.body.classList.contains("play-focus");
  const showDock = showJoystick || focused;
  const touchDuel = showJoystick && mode === "duel";
  const duelLayoutChanged = document.body.classList.contains("touch-duel") !== touchDuel;
  document.body.classList.toggle("touch-game", touchPlay);
  document.body.classList.toggle("touch-duel", touchDuel);
  $("#rotate-hint").hidden = !blocked;
  $("#arenas").hidden = blocked;
  $("#touch-controls").hidden = !showDock;
  $("#focus-seed").hidden = !focused || blocked;
  $("#joystick-group").hidden = !showJoystick;
  fullscreenButton.hidden = !humanPlay || (blocked && !showDock);
  $("#keyHelp").hidden = mode !== "human" || touchPlay;
  const actionHost = $(showDock ? "#touch-actions" : "#desktop-actions");
  if (controlActions.parentElement !== actionHost) actionHost.append(controlActions);
  $("#hint").textContent = touchPlay && mode === "human" ? "拖動搖桿移動，放開即停止。"
    : mode === "analysis" ? "" : MODES[mode];
  releaseJoystick();
  if (blocked && phase === "running") togglePause();
  syncButtons();
  if (duelLayoutChanged || (touchPlay && !portrait.matches)) window.scrollTo(0, 0);
}

function setPlayFocus(active) {
  document.body.classList.toggle("play-focus", active);
  fullscreenButton.textContent = active ? "退出全螢幕" : "全螢幕";
  syncTouchLayout();
  window.scrollTo(0, 0);
}

async function togglePlayFocus() {
  fullscreenButton.disabled = true;
  try {
    if (document.body.classList.contains("play-focus")) {
      if (document.fullscreenElement) await document.exitFullscreen();
      else setPlayFocus(false);
    } else {
      setPlayFocus(true);
      if (document.fullscreenEnabled) await document.documentElement.requestFullscreen({navigationUI: "hide"});
    }
  } catch {
    // Keep the focused game layout if the browser declines the fullscreen request.
  } finally {
    fullscreenButton.disabled = false;
    fullscreenButton.focus({preventScroll: true});
  }
}

async function getJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`無法讀取 ${path}（${response.status}）`);
  return response.json();
}

function error(message = "") {
  $("#error").textContent = message;
  $("#error").hidden = !message;
}

function getSeed() {
  if (seedField.value === "" || !seedField.checkValidity()) {
    seedField.reportValidity();
    return null;
  }
  return Number(seedField.value);
}

function renderSeedReadout() {
  const current = boards[0]?.arena.seed;
  const next = seedField.value === "" || !seedField.validity.valid ? null : Number(seedField.value);
  $("#focus-seed-value").textContent = current ?? "—";
  $("#focus-next-seed").hidden = next === null || current === undefined || current === next;
  $("#focus-next-seed-value").textContent = next ?? "";
}

function updateSeed() {
  if (phase === "ready" && config && seedField.value !== "" && seedField.validity.valid) {
    resetBoards(Number(seedField.value));
  } else {
    renderSeedReadout();
  }
}

function shuffleSeed() {
  const random = new Uint32Array(1);
  const previous = Number(seedField.value);
  const current = boards[0]?.arena.seed;
  do {
    crypto.getRandomValues(random);
  } while (random[0] === previous || random[0] === current);
  seedField.value = random[0];
  updateSeed();
}

async function sessionFor(id) {
  if (!runtime) {
    runtime = import("./vendor/ort.wasm.min.mjs").then(ort => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
      return ort;
    }).catch(err => {
      runtime = undefined;
      throw err;
    });
  }
  const ort = await runtime;
  if (!sessions.has(id)) {
    const modelPath = new URL(`./models/${id}.onnx`, import.meta.url).href;
    const loading = ort.InferenceSession.create(modelPath, {executionProviders: ["wasm"]}).catch(err => {
      sessions.delete(id);
      throw err;
    });
    sessions.set(id, loading);
  }
  return {ort, session: await sessions.get(id)};
}

function drawArena(board) {
  const {ctx, arena, color, trail, background} = board;
  const {width, height, playerRadius} = config;
  ctx.drawImage(background, 0, 0);
  for (const ball of arena.balls) {
    const gradient = ctx.createLinearGradient(ball.x - ball.vx * .095, ball.y - ball.vy * .095, ball.x, ball.y);
    gradient.addColorStop(0, "#ff805800");
    gradient.addColorStop(1, "#ff876ebd");
    ctx.strokeStyle = gradient;
    ctx.lineWidth = ball.radius * 1.2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(ball.x - ball.vx * .095, ball.y - ball.vy * .095);
    ctx.lineTo(ball.x, ball.y);
    ctx.stroke();
    ctx.fillStyle = "#ff8668";
    ctx.beginPath();
    ctx.arc(ball.x, ball.y, ball.radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffc7a8";
    ctx.lineWidth = .9;
    ctx.stroke();
    ctx.beginPath();
    ctx.fillStyle = "#ffd3ab";
    ctx.arc(ball.x, ball.y, 2, 0, Math.PI * 2);
    ctx.fill();
  }
  for (const [index, point] of trail.entries()) {
    ctx.globalAlpha = (index + 1) / trail.length * .30;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(point[0], point[1], 2 + index * .45, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  const player = arena.hit ? "#ff8771" : color;
  ctx.strokeStyle = player;
  ctx.fillStyle = player;
  ctx.beginPath();
  ctx.arc(arena.x, arena.y, playerRadius, 0, Math.PI * 2);
  ctx.globalAlpha = .22;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(arena.x, arena.y, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  for (const offset of [-1, 1]) {
    ctx.moveTo(arena.x + offset * 14, arena.y);
    ctx.lineTo(arena.x + offset * 18, arena.y);
    ctx.moveTo(arena.x, arena.y + offset * 14);
    ctx.lineTo(arena.x, arena.y + offset * 18);
  }
  ctx.stroke();
  if (arena.hit) {
    ctx.strokeStyle = "#ff866877";
    ctx.beginPath();
    ctx.arc(arena.x, arena.y, 25, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.fillStyle = "#7c957e";
  ctx.font = "10px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.fillText(`SEED ${arena.seed}`, width - 16, height - 14);
}

function courtBackground() {
  const {width, height} = config;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(width / 2, height / 2, 20, width / 2, height / 2, width * .58);
  gradient.addColorStop(0, "#15231a");
  gradient.addColorStop(1, "#0c130e");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#26372a";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 16; x < width; x += 32) {
    ctx.moveTo(x + .5, 0);
    ctx.lineTo(x + .5, height);
  }
  for (let y = 8; y < height; y += 32) {
    ctx.moveTo(0, y + .5);
    ctx.lineTo(width, y + .5);
  }
  ctx.stroke();
  ctx.strokeStyle = "#30483a";
  ctx.setLineDash([3, 5]);
  for (const r of [46, 98, 155]) {
    ctx.beginPath();
    ctx.arc(width / 2, height / 2, r, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = "#5f8369";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (const x of [9, width - 9]) {
    const dx = x < width / 2 ? 1 : -1;
    for (const y of [9, height - 9]) {
      const dy = y < height / 2 ? 1 : -1;
      ctx.moveTo(x + dx * 21, y);
      ctx.lineTo(x, y);
      ctx.lineTo(x, y + dy * 21);
    }
  }
  ctx.stroke();
  ctx.fillStyle = "#55725c";
  for (const fraction of [.25, .5, .75]) {
    for (const y of [0, height - 4]) ctx.fillRect(width * fraction - 8, y, 16, 4);
    for (const x of [0, width - 4]) ctx.fillRect(x, height * fraction - 8, 4, 16);
  }
  return canvas;
}

function createBoard(id, seed, background, maxSeconds) {
  const root = $("#arenaTemplate").content.firstElementChild.cloneNode(true);
  const canvas = root.querySelector("canvas");
  const find = key => root.querySelector(`[data-${key}]`);
  const color = COLORS[id];
  const title = id === "human" ? "人類玩家" : LABELS[id];
  root.style.setProperty("--player", color);
  find("role").textContent = title;
  const board = {
    id, title, color, root, find, background, ctx: canvas.getContext("2d"),
    arena: new Arena(config, seed, maxSeconds), trail: [], model: null,
  };
  $("#arenas").append(root);
  renderBoard(board);
  return board;
}

function renderBoard(board) {
  const {arena, root, find} = board;
  drawArena(board);
  find("chrono").firstChild.nodeValue = arena.seconds.toFixed(2);
  find("score").textContent = String(arena.score).padStart(4, "0");
  find("difficulty").textContent = `${Math.min(5, 1 + Math.floor(arena.difficulty * 5))}/5`;
  find("balls").textContent = String(arena.balls.length).padStart(2, "0");
  const status = arena.done ? (arena.hit ? "hit" : "clear") : phase;
  const statusText = {
    loading: "載入模型", ready: "待開始", running: "進行中", paused: "已暫停",
    hit: "已出局", clear: "已通關",
  };
  root.dataset.status = status;
  find("status").textContent = statusText[status] ?? "";
  const overlays = {
    ready: ["準備進入競技場", "點擊「開始回合」"],
    loading: ["載入模型中", "正在準備瀏覽器推論"],
    paused: ["已暫停", "按空白鍵或點擊繼續"],
    hit: ["回合結束", `存活 ${arena.seconds.toFixed(2)} 秒`],
    clear: ["挑戰完成", `存活 ${arena.maxSeconds} 秒`],
  };
  const overlay = overlays[status];
  root.querySelector(".overlay").hidden = !overlay;
  if (overlay) {
    find("overlay").textContent = overlay[0];
    find("overlay-sub").textContent = overlay[1];
  }
}

const qRows = ACTION_NAMES.map(name => {
  const row = document.createElement("div");
  row.className = "qrow";
  row.innerHTML = `<span>${name}</span><span class="qtrack"><i></i></span><output>—</output>`;
  $("#qvalues").append(row);
  return row;
});

function inspectDecision() {
  const id = mode === "compare" ? $("#telemetry-model").value : boards.find(board => board.id !== "human")?.id;
  const decision = boards.find(board => board.id === id)?.decision;
  const probabilities = id === "comparison-ppo";
  $("#telemetry-kind").textContent = probabilities ? "動作機率" : "Q VALUES";
  $("#value-readout").hidden = !probabilities;
  $("#state-value").textContent = probabilities && decision ? decision.value.toFixed(3) : "—";
  $("#action").textContent = decision ? ACTION_NAMES[decision.action] : "—";
  const values = decision?.scores;
  const best = values ? Math.max(...values) : 0;
  const worst = values ? Math.min(...values) : 0;
  for (const [i, row] of qRows.entries()) {
    const score = values?.[i];
    row.toggleAttribute("data-chosen", i === decision?.action);
    row.querySelector("output").textContent = score === undefined ? "—"
      : probabilities ? `${(100 * score).toFixed(1)}%` : score.toFixed(3);
    const width = score === undefined ? 0 : probabilities ? 100 * score : 12 + 88 * (score - worst) / (best - worst || 1);
    row.querySelector("i").style.width = `${width}%`;
  }
}

function modelIds() {
  const id = $("#model").value;
  if (mode === "human") return ["human"];
  if (mode === "duel") return ["human", id];
  if (mode === "compare") return $("#comparison-group").value === "algorithms"
    ? ALGORITHM_MODELS : ["untrained", "mid", "best", "optimized"];
  return [id];
}

function resetBoards(seed) {
  const ids = modelIds();
  $("#arenas").replaceChildren();
  $("#arenas").dataset.count = ids.length;
  const background = courtBackground();
  const maxSeconds = $("#duration").value === "extended" ? config.extendedSeconds : config.maxSeconds;
  boards = ids.map(id => createBoard(id, seed, background, maxSeconds));
  renderSeedReadout();
  if (mode === "compare") {
    const select = $("#telemetry-model"), previous = select.value;
    select.replaceChildren(...ids.map(id => new Option(LABELS[id], id)));
    select.value = ids.includes(previous) ? previous : ids.at(-1);
  }
  inspectDecision();
  syncButtons();
}

function syncButtons() {
  const blocked = needsLandscape();
  const pause = $("#pause");
  pause.disabled = blocked || !["running", "paused"].includes(phase);
  const pauseText = phase === "paused" ? "繼續" : "暫停";
  pause.textContent = $("#touch-controls").hidden ? (phase === "paused" ? "▶" : "Ⅱ") : pauseText;
  pause.title = pauseText;
  pause.setAttribute("aria-label", pauseText);
  const start = $("#start");
  start.disabled = !config || blocked || phase === "loading";
  start.innerHTML = phase === "loading" ? "載入中…"
    : phase === "ready" ? '<span aria-hidden="true">▶</span> 開始回合'
    : '<span aria-hidden="true">⟳</span> 重新開始';
  $("#rotate-message").textContent = phase === "paused"
    ? "回合已暫停。橫放後，按「繼續」接著玩。"
    : "橫向可以同時看見你和 AI 的場地。";
}

function humanAction() {
  if (stickPointer !== null) return stickAction;
  const held = (letter, arrow) => Number(keys.has(letter) || keys.has(arrow));
  const x = held("KeyD", "ArrowRight") - held("KeyA", "ArrowLeft");
  const y = held("KeyS", "ArrowDown") - held("KeyW", "ArrowUp");
  return [[5, 1, 6], [3, 0, 4], [7, 2, 8]][y + 1][x + 1];
}

async function choose(board) {
  if (board.id === "human") return {action: humanAction()};
  const {ort, session} = board.model;
  const size = session.inputMetadata[0].shape.at(-1);
  const state = board.arena.observation(size > 10 + 9 * config.nearestBalls);
  if (state.length !== size) throw new Error("模型輸入維度與觀察向量不一致。");
  const observation = new ort.Tensor("float32", state, [1, state.length]);
  const outputs = await session.run({observation});
  const scores = (outputs.action_probabilities ?? outputs.q_values).data;
  let action = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[action]) action = i;
  }
  return {action, scores, value: outputs.value?.data[0]};
}

function showResult() {
  if (mode !== "duel" && mode !== "compare") return;
  const highest = Math.max(...boards.map(board => board.arena.score));
  const winners = boards.filter(board => board.arena.score === highest).map(board => board.title);
  const result = document.createElement("div");
  result.className = "panel result";
  result.setAttribute("role", "status");
  const verdict = winners.length === 1 ? `${winners[0]}存活最久` : `${winners.join("、")}並列`;
  const details = document.createElement("span");
  details.className = "result-detail";
  details.textContent = ` · ${boards.map(board =>
    `${board.title} ${board.arena.seconds.toFixed(2)} 秒／${board.arena.score} 分`).join("　")}`;
  result.append(verdict, details);
  $("#arenas").append(result);
}

async function stepRound(id) {
  if (id !== roundId || phase !== "running") return;
  const start = performance.now();
  try {
    const active = boards.filter(board => !board.arena.done);
    // Keep WASM session runs sequential while all boards advance one logical tick together.
    const decisions = [];
    for (const board of active) decisions.push(await choose(board));
    if (id !== roundId || phase !== "running") return;
    for (const [i, board] of active.entries()) {
      const decision = decisions[i];
      board.trail.push([board.arena.x, board.arena.y]);
      if (board.trail.length > 5) board.trail.shift();
      board.arena.step(decision.action);
      board.decision = decision;
      renderBoard(board);
    }
    if (mode !== "human") inspectDecision();
    if (boards.every(board => board.arena.done)) {
      phase = "ended";
      releaseJoystick();
      syncButtons();
      showResult();
    } else {
      timer = setTimeout(() => stepRound(id), Math.max(0, 1000 / config.hz - (performance.now() - start)));
    }
  } catch (err) {
    if (id !== roundId) return;
    phase = "paused";
    releaseJoystick();
    syncButtons();
    boards.forEach(renderBoard);
    error(`推論失敗：${err.message}`);
  }
}

async function startRound() {
  if (!config || mode === "analysis" || phase === "loading" || needsLandscape()) return;
  const seed = getSeed();
  if (seed === null) return;
  clearTimeout(timer);
  const id = ++roundId;
  keys.clear();
  releaseJoystick();
  error();
  phase = mode === "human" ? "running" : "loading";
  resetBoards(seed);
  if (!portrait.matches && document.body.classList.contains("touch-game")) window.scrollTo(0, 0);
  try {
    for (const board of boards.filter(board => board.id !== "human")) {
      board.model = await sessionFor(board.id);
      if (id !== roundId) return;
    }
    phase = needsLandscape() ? "paused" : "running";
    boards.forEach(renderBoard);
    syncButtons();
    if (phase === "running") {
      const canvas = boards[0].root.querySelector("canvas");
      canvas.tabIndex = -1;
      canvas.focus({preventScroll: true});
      stepRound(id);
    }
  } catch (err) {
    if (id !== roundId) return;
    phase = "ready";
    resetBoards(seed);
    error(`模型載入失敗：${err.message}`);
  }
}

function togglePause() {
  keys.clear();
  releaseJoystick();
  if (phase === "running") {
    phase = "paused";
    roundId++;
    clearTimeout(timer);
  } else if (phase === "paused" && !needsLandscape()) {
    phase = "running";
    stepRound(++roundId);
  }
  boards.forEach(renderBoard);
  syncButtons();
}

async function selectMode(next) {
  mode = next;
  clearTimeout(timer);
  const id = ++roundId;
  phase = "ready";
  keys.clear();
  error();
  for (const button of document.querySelectorAll("[data-mode]")) {
    if (button.dataset.mode === mode) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  $("#play").hidden = mode === "analysis";
  $("#analysis").hidden = mode !== "analysis";
  syncTouchLayout();
  if (mode === "analysis") {
    $("#analysis").textContent = "載入實驗資料…";
    try {
      dataPromise ??= Promise.all([getJSON("./data/analysis.json"), getJSON("./data/optimization/analysis.json"),
        getJSON("./data/algorithms/analysis.json")])
        .catch(err => { dataPromise = undefined; throw err; });
      const [results, continuation, algorithms] = await dataPromise;
      if (mode === "analysis" && id === roundId) {
        renderAnalysis(results);
        renderOptimization(continuation);
        renderAlgorithms(algorithms);
      }
    } catch (err) {
      if (mode === "analysis" && id === roundId) {
        $("#analysis").textContent = "";
        error(`無法載入實驗資料：${err.message}`);
      }
    }
    return;
  }
  $("#play").classList.toggle("wide", mode === "duel" || mode === "compare");
  $("#telemetry").hidden = mode === "human";
  $("#modelField").hidden = $("#model").hidden = mode === "human" || mode === "compare";
  $("#comparisonField").hidden = $("#comparison-group").hidden = mode !== "compare";
  $("#telemetryField").hidden = $("#telemetry-model").hidden = mode !== "compare";
  $("#modeName").textContent = MODE_NAMES[mode];
  resetBoards(seedField.checkValidity() && seedField.value ? Number(seedField.value) : 830003);
}

function chart(canvas, points, title, raw, trend, extra = []) {
  if (!points.length) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const pad = {left: 62, right: 17, top: 13, bottom: 32};
  const values = points.flatMap(p => [p[raw], trend ? p[trend] : null, ...extra.map(series => p[series.key])])
    .filter(Number.isFinite);
  if (!values.length) return;
  let lower = Math.min(...values), upper = Math.max(...values);
  const margin = Math.max((upper - lower) * .08, .005);
  lower -= margin;
  upper += margin;
  const stepMin = 0, stepMax = points.at(-1).step || 1;
  const x = value => pad.left + (value - stepMin) / (stepMax - stepMin) * (w - pad.left - pad.right);
  const y = value => h - pad.bottom - (value - lower) / (upper - lower) * (h - pad.top - pad.bottom);
  ctx.fillStyle = "#111713";
  ctx.fillRect(0, 0, w, h);
  ctx.font = "15px Consolas, monospace";
  for (let i = 0; i <= 4; i++) {
    const level = lower + (upper - lower) * i / 4;
    ctx.strokeStyle = "#293a2e";
    ctx.beginPath();
    ctx.moveTo(pad.left, y(level));
    ctx.lineTo(w - pad.right, y(level));
    ctx.stroke();
    ctx.fillStyle = "#a0ad9e";
    ctx.textAlign = "right";
    ctx.fillText(level.toFixed(raw === "loss" ? 3 : 1), pad.left - 7, y(level) + 5);
    const step = stepMax * i / 4;
    ctx.textAlign = i === 4 ? "right" : "center";
    ctx.fillText(step >= 1000 ? `${(step / 1000).toFixed(0)}k` : String(Math.round(step)), x(step), h - 10);
  }
  function line(key, color, width) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    let first = true;
    for (const point of points) {
      if (!Number.isFinite(point[key])) continue;
      if (first) ctx.moveTo(x(point.step), y(point[key]));
      else ctx.lineTo(x(point.step), y(point[key]));
      first = false;
    }
    ctx.stroke();
  }
  line(raw, trend ? "#789b796b" : "#cbf870", trend ? 1.2 : 2.5);
  if (trend) line(trend, "#cbf870", 2.5);
  for (const series of extra) line(series.key, series.color, 2.2);
  canvas.setAttribute("aria-label", title);
}

function renderAnalysis(results) {
  const node = $("#analysis");
  const best = results.results.find(row => row.id === "best");
  const random = results.results.find(row => row.id === "random");
  const percent = value => `${(value * 100).toFixed(2)}%`;
  const fields = [
    [`${best.mean.toFixed(2)} s`, "最佳模型平均存活"],
    [`${((best.mean - random.mean) / random.mean * 100).toFixed(1)}%`, "相對隨機策略的存活增幅"],
    [percent(best.threshold_rate), `最佳模型存活 ≥ ${results.threshold} 秒`],
  ];
  const metrics = fields.map(([value, label]) => `<div class="panel metric"><span>${label}</span><strong>${value}</strong></div>`).join("");
  const charts = [
    ["每回合 Reward", "reward", "reward_avg"],
    ["每回合 Loss", "loss", "loss_avg"],
    ["訓練生存時間（秒）", "seconds", "seconds_avg"],
    ["驗證集平均生存時間（秒）", "mean", null],
  ];
  const figures = charts.map(([title, key, trend]) => `<article class="panel chart"><h2>${title}</h2><figure><canvas id="chart-${key}" width="640" height="245" role="img"></canvas><figcaption><i></i>${trend ? "最近 100 回合移動平均" : "每次獨立驗證結果"} · 橫軸為訓練互動步數</figcaption></figure></article>`).join("");
  const rows = results.results.map(row => `<tr class="${row.id === "best" ? "best" : ""}"><td>${row.label}</td><td>${row.step === null ? "—" : row.step.toLocaleString("zh-TW")}</td><td>${row.mean.toFixed(2)}</td><td>${row.median.toFixed(2)}</td><td>${row.max.toFixed(2)}</td><td>${row.std.toFixed(2)}</td><td>${percent(row.threshold_rate)}</td><td>${percent(row.clear_rate)}</td></tr>`).join("");
  const c = results.training;
  node.innerHTML = `
    <div class="metrics">${metrics}</div>
    <div class="chart-grid">${figures}</div>
    <article class="panel data-panel">
      <h2>獨立測試集 · ${results.test_count} 個固定種子</h2>
      <div class="table-wrap"><table><thead><tr><th>策略</th><th>互動步數</th><th>平均秒數</th><th>中位數</th><th>最長秒數</th><th>標準差</th><th>≥ ${results.threshold} 秒</th><th>通關率</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p><a href="./data/test_rounds.csv" download>下載逐回合測試資料</a>　<a href="./data/training_episodes.csv" download>下載完整訓練紀錄</a>　<a href="./data/validation.csv" download>下載驗證紀錄</a></p>
    </article>
    <article class="panel data-panel">
      <h2>模型架構與訓練參數</h2>
      <p>Double DQN · 64 → 128 → 128 → 9 · ReLU · Adam · Huber Loss</p>
      <p>學習率 ${c.learning_rate} · 折扣因子 γ ${c.gamma} · 批次 ${c.batch_size} · Replay 容量 ${c.replay_capacity.toLocaleString("zh-TW")} · 目標網路每 ${c.target_every_updates} 次更新同步 · ε 從 ${c.epsilon_initial} 降至 ${c.epsilon_final}</p>
      <p>初始亂數種子 ${c.seed} · ${c.rollouts} 個同步環境 · 總互動 ${c.actual_steps.toLocaleString("zh-TW")} 步 · 驗證集 ${results.validation_count} 個獨立種子</p>
    </article>`;
  for (const [title, key, trend] of charts) {
    chart($(`#chart-${key}`), key === "mean" ? results.validation : results.curves, title, key, trend);
  }
}

function renderOptimization(data) {
  const {winner, runs, test_results: tests} = data;
  const percent = rate => `${(rate * 100).toFixed(2)}%`;
  const find = (id, limit) => tests.find(row => row.id === id && row.limit === limit);
  const before = find("original-best", config.extendedSeconds);
  const after = find(winner.id, config.extendedSeconds);
  const short = find(winner.id, config.maxSeconds);
  const tableRows = runs.map(run => {
    const c = run.config;
    const heldOut = find(run.id, config.extendedSeconds);
    return `<tr class="${run.id === winner.id ? "best" : ""}"><td>${run.label}</td>
      <td>${c.learning_rate}</td><td>${c.epsilon_initial} → ${c.epsilon_final}</td>
      <td>${run.step.toLocaleString("zh-TW")}</td><td>${run.validation_mean.toFixed(2)}</td>
      <td>${heldOut.mean.toFixed(2)}</td><td>${percent(heldOut.rate_30)}</td></tr>`;
  }).join("");
  const container = document.createElement("section");
  container.className = "analysis";
  container.id = "optimization";
  container.setAttribute("aria-label", "續訓實驗");
  container.innerHTML = `
    <h2 class="analysis-title">續訓實驗</h2>
    <div class="metrics">
      <div class="panel metric"><span>48 秒耐力測試平均</span><strong>${after.mean.toFixed(2)} s</strong></div>
      <div class="panel metric"><span>原最佳耐力測試平均</span><strong>${before.mean.toFixed(2)} s</strong></div>
      <div class="panel metric"><span>續訓最佳存活 ≥ 30 秒</span><strong>${percent(after.rate_30)}</strong></div>
    </div>
    <article class="panel chart">
      <h2>續訓驗證曲線 · ${data.validation_count} 個固定種子</h2>
      <figure><canvas id="optimization-validation" width="1000" height="280" role="img"></canvas>
      <figcaption>橫軸為各組新增互動步數 · 縱軸為 48 秒耐力平均生存時間</figcaption></figure>
      <div id="optimization-legend" class="series-key" aria-label="實驗圖例"></div>
    </article>
    <div class="chart-grid">
      <article class="panel chart"><h2>續訓最佳組 Reward</h2><figure><canvas id="optimization-reward" width="640" height="245" role="img"></canvas>
        <figcaption><i></i>最近 100 回合移動平均</figcaption></figure></article>
      <article class="panel chart"><h2>續訓最佳組 Loss</h2><figure><canvas id="optimization-loss" width="640" height="245" role="img"></canvas>
        <figcaption><i></i>最近 100 回合移動平均</figcaption></figure></article>
    </div>
    <article class="panel data-panel" id="optimized-tests">
      <h2>續訓組別比較 · ${data.test_count} 個新測試種子</h2>
      <div class="table-wrap"><table><thead><tr><th>組別</th><th>學習率</th><th>ε 起迄</th><th>最佳新增步數</th><th>驗證均值</th><th>測試均值</th><th>≥ 30 秒</th></tr></thead>
      <tbody>${tableRows}</tbody></table></div>
      <p>勝出組為「${winner.label}」，累計 ${winner.total_step.toLocaleString("zh-TW")} 步。48 秒耐力回合在第 24 秒後維持最高難度。原 24 秒規則下，續訓最佳在新測試種子的平均為 ${short.mean.toFixed(2)} 秒。</p>
      <p><a href="./data/optimization/test_rounds.csv" download>下載逐回合新測試</a>　<a href="./data/optimization/training_episodes.csv" download>下載續訓紀錄</a>　<a href="./data/optimization/validation.csv" download>下載續訓驗證</a></p>
    </article>
    <h2 class="analysis-title">原始 24 秒實驗</h2>`;
  $("#analysis").prepend(container);
  const chartRows = new Map();
  for (const run of runs) {
    for (const result of run.validation) {
      if (!chartRows.has(result.step)) chartRows.set(result.step, {step: result.step});
      chartRows.get(result.step)[run.id] = result.mean;
    }
  }
  const points = [...chartRows.values()].sort((a, b) => a.step - b.step);
  const ordered = [winner, ...runs.filter(run => run.id !== winner.id)];
  for (const [i, run] of ordered.entries()) {
    const key = document.createElement("span"), swatch = document.createElement("i");
    swatch.style.backgroundColor = i === 0 ? "#cbf870" : run.color;
    key.append(swatch, run.label);
    $("#optimization-legend").append(key);
  }
  chart($("#optimization-validation"), points, "各組續訓驗證平均生存", winner.id, null,
    ordered.slice(1).map(run => ({key: run.id, color: run.color})));
  chart($("#optimization-reward"), data.curves, "續訓最佳組 Reward", "reward", "reward_avg");
  chart($("#optimization-loss"), data.curves, "續訓最佳組 Loss", "loss", "loss_avg");
}

function renderAlgorithms(data) {
  const winner = data.summaries.find(row => row.algorithm === data.winner);
  const labels = Object.fromEntries(data.summaries.map(row => [row.algorithm, row.label]));
  const order = [data.winner, ...Object.keys(labels).filter(id => id !== data.winner)];
  const otherLines = order.slice(1).map(id => ({key: id, color: COLORS[`comparison-${id}`]}));
  const summaryRows = data.summaries.map(row => `<tr class="${row.algorithm === data.winner ? "best" : ""}">
    <td>${row.label}</td><td>${row.mean.toFixed(2)}</td><td>${row.median.toFixed(2)}</td>
    <td>${row.std.toFixed(2)}</td><td>${row.max.toFixed(2)}</td>
    <td>${row.mean_wall_seconds.toFixed(1)} s</td><td>${row.mean_validation_auc.toFixed(2)}</td></tr>`).join("");
  const convergenceRows = data.runs.map(run => {
    const reached = run.convergence;
    return `<tr><td>${run.label}</td><td>${run.training_seed}</td>
      <td>${reached ? reached.step.toLocaleString("zh-TW") : "預算內未達"}</td>
      <td>${reached ? `${reached.wall_seconds.toFixed(1)} s` : "—"}</td>
      <td>${run.best.step.toLocaleString("zh-TW")}</td><td>${run.wall_seconds.toFixed(1)} s</td></tr>`;
  }).join("");
  const section = document.createElement("section");
  section.className = "analysis";
  section.id = "algorithm-analysis";
  section.innerHTML = `
    <h2 class="analysis-title">DQN、Double DQN 與 PPO</h2>
    <div class="metrics">
      <div class="panel metric"><span>獨立測試平均第一</span><strong>${winner.label}</strong></div>
      <div class="panel metric"><span>最佳平均生存時間</span><strong>${winner.mean.toFixed(2)} s</strong></div>
      <div class="panel metric"><span>每次訓練互動步數</span><strong>${data.budget.toLocaleString("zh-TW")}</strong></div>
    </div>
    <div class="chart-grid">
      <article class="panel chart"><h2>驗證平均生存時間</h2><figure>
        <canvas id="algorithm-validation" width="640" height="245" role="img"></canvas>
        <figcaption>每種方法兩個訓練種子的平均，使用 ${data.validation_count} 個共用驗證種子。</figcaption>
        <div id="algorithm-legend" class="series-key" aria-label="演算法圖例"></div>
      </figure></article>
      <article class="panel chart"><h2>展示模型的訓練 Reward</h2><figure>
        <canvas id="algorithm-reward" width="640" height="245" role="img"></canvas>
        <figcaption>最近 100 回合移動平均 · 橫軸為環境互動步數</figcaption>
      </figure></article>
    </div>
    <article class="panel data-panel">
      <h2>固定步數測試 · 同一組 ${data.test_count} 個獨立種子</h2>
      <div class="table-wrap"><table id="algorithm-scores">
        <thead><tr><th>演算法</th><th>平均秒數</th><th>中位數</th><th>標準差</th><th>最長秒數</th><th>平均訓練耗時</th><th>驗證曲線均值</th></tr></thead>
        <tbody>${summaryRows}</tbody></table></div>
      <p>每種方法各訓練 ${data.training_seeds.length} 輪，使用相同 48 秒耐力規則與 91 維觀察。</p>
      <p><a href="./data/algorithms/test_rounds.csv" download>下載逐回合測試</a>　<a href="./data/algorithms/validation.csv" download>下載驗證與耗時</a>　<a href="./data/algorithms/training_episodes.csv" download>下載訓練紀錄</a></p>
    </article>
    <article class="panel data-panel">
      <h2>達到 ${data.convergence_goal} 秒驗證均值的速度</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>演算法</th><th>訓練種子</th><th>達標步數</th><th>達標耗時</th><th>最佳步數</th><th>總耗時</th></tr></thead>
        <tbody>${convergenceRows}</tbody></table></div>
    </article>`;
  $("#analysis").prepend(section);
  const validation = new Map(), reward = new Map();
  for (const id of order) {
    const repeats = data.runs.filter(run => run.algorithm === id);
    for (const [i, point] of repeats[0].validation.entries()) {
      if (!validation.has(point.step)) validation.set(point.step, {step: point.step});
      validation.get(point.step)[id] = repeats.reduce((acc, run) => acc + run.validation[i].mean, 0) / repeats.length;
    }
    for (const point of data.curves[id]) {
      if (!reward.has(point.step)) reward.set(point.step, {step: point.step});
      reward.get(point.step)[id] = point.reward_avg;
    }
    const key = document.createElement("span"), swatch = document.createElement("i");
    swatch.style.backgroundColor = id === data.winner ? "#cbf870" : COLORS[`comparison-${id}`];
    key.append(swatch, labels[id]);
    $("#algorithm-legend").append(key);
  }
  const points = map => [...map.values()].sort((left, right) => left.step - right.step);
  chart($("#algorithm-validation"), points(validation), "三種演算法的驗證平均生存", data.winner, null, otherLines);
  chart($("#algorithm-reward"), points(reward), "三種演算法的訓練 Reward 移動平均", data.winner, null, otherLines);
}

const optionOrder = ["optimized", ...ALGORITHM_MODELS, "best", "mid", "early", "untrained"];
for (const id of optionOrder) $("#model").add(new Option(LABELS[id], id));
$("#start").addEventListener("click", startRound);
$("#pause").addEventListener("click", togglePause);
fullscreenButton.addEventListener("click", togglePlayFocus);
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && document.body.classList.contains("play-focus")) setPlayFocus(false);
});
joystick.addEventListener("pointerdown", event => {
  if (stickPointer !== null || event.button !== 0) return;
  stickPointer = event.pointerId;
  joystick.setPointerCapture(stickPointer);
  joystick.classList.add("held");
  moveJoystick(event);
});
joystick.addEventListener("pointermove", moveJoystick);
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  joystick.addEventListener(name, event => {
    if (event.pointerId === stickPointer) releaseJoystick();
  });
}
touchPointer.addEventListener("change", syncTouchLayout);
portrait.addEventListener("change", syncTouchLayout);
$("#comparison-group").addEventListener("change", () => selectMode("compare"));
$("#telemetry-model").addEventListener("change", inspectDecision);
$("#shuffle").addEventListener("click", shuffleSeed);
$("#focus-shuffle").addEventListener("click", shuffleSeed);
seedField.addEventListener("change", updateSeed);
$("#model").addEventListener("change", () => {
  if (phase === "ready" && config) selectMode(mode);
});
$("#duration").addEventListener("change", () => {
  if (phase === "ready" && config) selectMode(mode);
});
for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => { if (config) selectMode(button.dataset.mode); });
}
window.addEventListener("keydown", event => {
  if (event.code === "Escape" && !document.fullscreenElement && document.body.classList.contains("play-focus")) {
    setPlayFocus(false);
    fullscreenButton.focus({preventScroll: true});
  }
  if (mode === "analysis" || event.target.matches("input, select")) return;
  if (inputKeys.has(event.code) && (mode === "human" || mode === "duel")) {
    event.preventDefault();
    keys.add(event.code);
  }
  if (event.code === "Space" && !event.repeat && !event.target.matches("button, a")) {
    event.preventDefault();
    if (phase === "running" || phase === "paused") togglePause();
    else startRound();
  }
});
window.addEventListener("keyup", event => keys.delete(event.code));
window.addEventListener("blur", () => {
  keys.clear();
  releaseJoystick();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) releaseJoystick();
  if (document.hidden && phase === "running") togglePause();
});

try {
  config = await getJSON("./arena.json");
  $("#duration").options[0].textContent = `${config.maxSeconds} 秒標準回合`;
  $("#duration").options[1].textContent = `${config.extendedSeconds} 秒耐力回合`;
  selectMode(mode);
} catch (err) {
  error(`競技場初始化失敗：${err.message}`);
}
