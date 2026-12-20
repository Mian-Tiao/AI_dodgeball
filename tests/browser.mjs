import assert from "node:assert/strict";
import {readFile, writeFile} from "node:fs/promises";
import {chromium} from "playwright-core";

const base = process.argv[2] ?? "http://127.0.0.1:8765";
const run = process.argv[3] ?? "runs/main";
const optimizationRun = process.argv[4] ?? "runs/optimization";
const comparisonRun = process.argv[5] ?? "runs/algorithm-comparison";
const executablePath = process.env.ARENA_CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const fixtures = await Promise.all([run, optimizationRun].map(async directory =>
  JSON.parse(await readFile(`${directory}/onnx_fixture.json`, "utf8"))));
const comparisonFixture = JSON.parse(await readFile(`${comparisonRun}/onnx_fixture.json`, "utf8"));
const browser = await chromium.launch({executablePath, headless: true, args: ["--disable-gpu"]});
const denied = [], errors = [];

try {
  const context = await browser.newContext({viewport: {width: 1366, height: 768}});
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === base) return route.continue();
    denied.push(route.request().url());
    return route.abort();
  });
  const page = await context.newPage();
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(base);
  await page.locator("canvas").waitFor({state: "visible"});
  assert.ok(await page.locator(".hud").evaluate(hud => hud.getBoundingClientRect().bottom <= innerHeight),
    "The entire HUD is visible at laptop size");
  await page.screenshot({path: `${comparisonRun}/desktop.png`});

  const wasm = await page.evaluate(async datasets => {
    const ort = await import("/vendor/ort.wasm.min.mjs");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("/vendor/", location.href).href;
    const verification = {};
    const argmax = values => values.indexOf(Math.max(...values));
    for (const {observations, q_values} of datasets) {
      const input = new ort.Tensor("float32", Float32Array.from(observations.flat()),
        [observations.length, observations[0].length]);
      for (const [key, expected] of Object.entries(q_values)) {
        const session = await ort.InferenceSession.create(`/models/${key}.onnx`, {executionProviders: ["wasm"]});
        const {q_values: result} = await session.run({observation: input});
        let maxError = 0, matches = 0;
        for (const [i, row] of expected.entries()) {
          const actual = Array.from(result.data.subarray(i * 9, i * 9 + 9));
          matches += Number(argmax(actual) === argmax(row));
          actual.forEach((value, j) => { maxError = Math.max(maxError, Math.abs(value - row[j])); });
        }
        await session.release();
        verification[key] = {observations: observations.length, max_abs_q_error: maxError, greedy_matches: matches};
      }
    }
    return verification;
  }, fixtures);
  for (const result of Object.values(wasm)) {
    assert.equal(result.greedy_matches, result.observations);
    assert.ok(result.max_abs_q_error < 1e-5);
  }

  const comparisonWasm = await page.evaluate(async ({observations, models}) => {
    const ort = await import("/vendor/ort.wasm.min.mjs");
    const input = new ort.Tensor("float32", Float32Array.from(observations.flat()), [observations.length, 91]);
    const records = {};
    for (const [id, reference] of Object.entries(models)) {
      const session = await ort.InferenceSession.create(`/models/${id}.onnx`, {executionProviders: ["wasm"]});
      const result = await session.run({observation: input});
      const names = Object.keys(reference);
      const scores = names.includes("action_probabilities") ? "action_probabilities" : "q_values";
      const error = {};
      for (const key of names) {
        const actual = result[key].data, expected = reference[key].flat();
        if (actual.length !== expected.length) throw new Error(`Output shape mismatch for ${id} ${key}`);
        error[key] = expected.reduce((worst, value, i) => Math.max(worst, Math.abs(actual[i] - value)), 0);
      }
      let matches = 0, probabilityError = 0;
      const argmax = values => values.indexOf(Math.max(...values));
      for (const [i, expected] of reference[scores].entries()) {
        const actual = result[scores].data.subarray(i * 9, (i + 1) * 9);
        matches += Number(argmax(expected) === argmax(actual));
        if (scores === "action_probabilities") {
          probabilityError = Math.max(probabilityError, Math.abs(actual.reduce((acc, p) => acc + p, 0) - 1));
        }
      }
      await session.release();
      records[id] = {observations: observations.length, greedy_matches: matches, max_abs_error: error, probabilityError};
    }
    return records;
  }, comparisonFixture);
  for (const result of Object.values(comparisonWasm)) {
    assert.equal(result.greedy_matches, result.observations);
    assert.ok(Math.max(...Object.values(result.max_abs_error)) < 1e-5);
    assert.ok(result.probabilityError < 1e-6);
  }

  const replay = await page.evaluate(async () => {
    const [{Arena}, ort, config, analysis, raw] = await Promise.all([
      import("/arena.mjs"), import("/vendor/ort.wasm.min.mjs"),
      fetch("/arena.json").then(r => r.json()),
      fetch("/data/optimization/analysis.json").then(r => r.json()),
      fetch("/data/optimization/test_rounds.csv").then(r => r.text()),
    ]);
    const [header, ...lines] = raw.trim().split(/\r?\n/);
    const keys = header.split(",");
    const row = lines.map(line => Object.fromEntries(line.split(",").map((value, i) => [keys[i], value])))
      .find(item => item.strategy === analysis.winner.id && Number(item.limit) === config.extendedSeconds
        && Number(item.seconds) >= 30 && item.hit === "True");
    if (!row) throw new Error("No held-out 30-second replay.");
    const seed = Number(row.seed), expected = Number(row.seconds);
    const arena = new Arena(config, seed, config.extendedSeconds);
    const session = await ort.InferenceSession.create("/models/optimized.onnx", {executionProviders: ["wasm"]});
    const clearance = session.inputMetadata[0].shape.at(-1) > 10 + 9 * config.nearestBalls;
    while (!arena.done) {
      const state = arena.observation(clearance);
      const {q_values: qValues} = await session.run({observation: new ort.Tensor("float32", state, [1, state.length])});
      arena.step(qValues.data.indexOf(Math.max(...qValues.data)));
    }
    await session.release();
    return {seed, expected, actual: arena.seconds, score: arena.score};
  });
  assert.equal(replay.actual, replay.expected);
  assert.equal(replay.score, Math.floor(Math.round(replay.expected * 15) * 100 / 15));

  const select = id => page.locator(`[data-mode="${id}"]`).click();
  const status = state => page.locator(`.arena[data-status="${state}"]`);
  const start = () => page.locator("#start").click();
  const pause = () => page.locator("#pause").click();
  await start();
  await status("running").waitFor();
  await page.waitForFunction(() => document.querySelector(".qrow[data-chosen] output")?.textContent.includes("."));
  assert.equal(await page.locator(".qrow").count(), 9);
  await pause();
  await status("paused").waitFor();
  const time = await page.locator("[data-chrono]").textContent();
  await page.waitForTimeout(200);
  assert.equal(await page.locator("[data-chrono]").textContent(), time);
  await pause();
  await status("running").waitFor();
  await page.screenshot({path: `${comparisonRun}/ai-playing.png`});

  await select("human");
  await start();
  await status("running").waitFor();
  await page.keyboard.down("ArrowLeft");
  await page.keyboard.down("KeyW");
  await page.waitForTimeout(320);
  await page.keyboard.up("ArrowLeft");
  await page.keyboard.up("KeyW");
  const moved = await page.locator(".arena canvas").evaluate(canvas => {
    const bitmap = canvas.getContext("2d").getImageData(190, 90, 125, 125).data;
    for (let idx = 0; idx < bitmap.length; idx += 4) {
      if (bitmap[idx] === 139 && bitmap[idx + 1] === 224 && bitmap[idx + 2] === 251) return true;
    }
    return false;
  });
  assert.ok(moved, "WASD and arrow keys move the player northwest after starting");
  await page.keyboard.press("Space");
  await status("paused").waitFor();

  await select("duel");
  await page.locator("#model").selectOption("untrained");
  await page.locator("#seed").fill("830003");
  await start();
  await page.waitForFunction(() => document.querySelectorAll('.arena[data-status="running"]').length === 2);
  await pause();
  assert.equal(await status("paused").count(), 2);
  assert.equal(new Set(await page.locator("[data-chrono]").allTextContents()).size, 1);
  assert.equal(new Set(await page.locator("[data-balls]").allTextContents()).size, 1);
  await pause();
  await page.locator(".result").waitFor({timeout: 28_000});
  assert.match(await page.locator(".result").textContent(), /人類玩家.*未訓練/u);

  await page.locator("#model").selectOption("comparison-ppo");
  await start();
  await page.waitForFunction(() => document.querySelectorAll('.arena[data-status="running"]').length === 2);
  await page.waitForFunction(() => document.querySelector(".qrow[data-chosen] output")?.textContent.endsWith("%"));
  assert.equal(await page.locator("#telemetry-kind").textContent(), "動作機率");
  assert.ok(Number.isFinite(Number(await page.locator("#state-value").textContent())));
  const probabilities = await page.locator(".qrow output").allTextContents();
  assert.ok(Math.abs(probabilities.reduce((sum, p) => sum + Number(p.slice(0, -1)), 0) - 100) < 0.6);
  await page.screenshot({path: `${comparisonRun}/ppo-duel.png`});

  await select("compare");
  await page.locator("#duration").selectOption("extended");
  await start();
  await page.waitForFunction(() => document.querySelectorAll('.arena[data-status="running"]').length === 3);
  assert.deepEqual(await page.locator("[data-role]").allTextContents(), ["DQN", "Double DQN", "PPO"]);
  await pause();
  assert.equal(new Set(await page.locator("[data-chrono]").allTextContents()).size, 1);
  assert.equal(new Set(await page.locator("[data-balls]").allTextContents()).size, 1);
  await page.locator("#telemetry-model").selectOption("comparison-double-dqn");
  assert.equal(await page.locator("#telemetry-kind").textContent(), "Q VALUES");
  assert.equal(await page.locator("#value-readout").isHidden(), true);
  await page.locator("#telemetry-model").selectOption("comparison-ppo");
  assert.equal(await page.locator("#value-readout").isVisible(), true);
  await pause();
  await page.screenshot({path: `${comparisonRun}/compare.png`});

  await page.locator("#comparison-group").selectOption("checkpoints");
  await start();
  await page.waitForFunction(() => document.querySelectorAll('.arena[data-status="running"]').length === 4);
  assert.deepEqual(await page.locator("[data-role]").allTextContents(), ["未訓練", "訓練中期", "原最佳模型", "續訓最佳"]);

  await select("analysis");
  await page.locator("#algorithm-validation").waitFor();
  assert.equal(await page.locator("#algorithm-scores tbody tr").count(), 3);
  assert.equal(await page.locator("#optimized-tests table tbody tr").count(), 8);
  assert.equal(await page.locator("#analysis canvas").count(), 9);
  const download = await page.request.get(`${base}/data/algorithms/test_rounds.csv`);
  assert.equal(download.status(), 200);
  assert.equal((await download.text()).trim().split(/\r?\n/).length, 1153);
  await page.screenshot({path: `${comparisonRun}/analysis.png`, fullPage: true});

  await page.setViewportSize({width: 390, height: 850});
  await select("ai");
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({path: `${comparisonRun}/mobile.png`, fullPage: true});
  assert.deepEqual(denied, [], "All requests must stay on localhost");
  assert.deepEqual(errors, [], "No uncaught browser errors");

  const result = {browser: `Chrome ${browser.version()}`, modes: 5, network: "localhost only",
    wasm: {...wasm, ...comparisonWasm}, replay};
  await writeFile(`${comparisonRun}/browser_verification.json`, JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 2));
} finally {
  await browser.close();
}
