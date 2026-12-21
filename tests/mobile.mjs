import assert from "node:assert/strict";
import {chromium} from "playwright-core";

const url = process.argv[2] ?? "http://127.0.0.1:8820/";
const executablePath = process.env.ARENA_CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const browser = await chromium.launch({executablePath, headless: true, args: ["--disable-gpu"]});

try {
  const page = await browser.newPage({viewport: {width: 390, height: 784}, isMobile: true, hasTouch: true});
  const client = await page.context().newCDPSession(page);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(url);
  const arenas = page.locator(".arena");
  await arenas.first().waitFor();
  const mode = name => page.locator(`[data-mode="${name}"]`).tap();
  const joystick = page.locator("#joystick");
  const start = page.locator("#start");
  const pause = page.locator("#pause");
  const fullscreen = page.locator("#fullscreen");
  const shuffle = page.locator("#focus-shuffle");
  const currentSeed = page.locator("#focus-seed-value");
  const nextSeed = page.locator("#focus-next-seed-value");
  const tabs = page.locator(".tabs");
  const readTime = async () => parseFloat(await page.locator("[data-chrono]").first().textContent());

  async function waitForSteps(count) {
    const time = await readTime();
    await page.waitForFunction(target =>
      parseFloat(document.querySelector("[data-chrono]").textContent) >= target, time + count / 15 - .012);
  }

  function playerPosition() {
    return arenas.first().locator("canvas").evaluate(canvas => {
      const {width, height} = canvas;
      const data = canvas.getContext("2d").getImageData(0, 0, width, height).data;
      let x = 0, y = 0, count = 0;
      for (let index = 0; index < width * height; index++) {
        const pixel = index * 4;
        if (data[pixel] === 139 && data[pixel + 1] === 224 && data[pixel + 2] === 251) {
          x += index % width;
          y += Math.floor(index / width);
          count++;
        }
      }
      return count ? [Math.round(x / count), Math.round(y / count)] : null;
    });
  }

  await mode("human");
  await joystick.waitFor();
  await start.tap();
  const center = await playerPosition();
  const bounds = await joystick.boundingBox();
  assert.ok(center && bounds);
  assert.ok(bounds.width >= 130, "Portrait has a large touch target");
  const x = bounds.x + bounds.width / 2, y = bounds.y + bounds.height / 2;
  const scroll = await page.evaluate(() => scrollY);
  const touch = (type, points = []) => client.send("Input.dispatchTouchEvent", {type, touchPoints: points});
  await touch("touchStart", [{x, y}]);
  await touch("touchMove", [{x: x - bounds.width * .56, y: y - bounds.height * .56}]);
  await waitForSteps(5);
  const diagonal = await playerPosition();
  assert.ok(diagonal[0] < center[0] - 15 && diagonal[1] < center[1] - 15, "Drag northwest outside the pad moves diagonally");
  assert.equal(await page.evaluate(() => scrollY), scroll, "Dragging the pad does not scroll the page");
  await touch("touchEnd");
  await waitForSteps(2);
  const stopped = await playerPosition();
  await waitForSteps(4);
  assert.deepEqual(await playerPosition(), stopped, "Releasing the pad stops the player while the timer continues");

  await pause.tap();
  const soloTime = await readTime();
  await page.setViewportSize({width: 691, height: 266});
  await fullscreen.tap();
  await page.waitForFunction(() => document.fullscreenElement === document.documentElement);
  assert.equal(await fullscreen.textContent(), "退出全螢幕");
  assert.equal(await tabs.isHidden(), true);
  assert.equal(await arenas.count(), 1);
  assert.equal(await joystick.isVisible(), true);
  assert.equal(await page.locator("#joystick-help").isHidden(), true);
  const soloCanvas = await arenas.first().locator("canvas").boundingBox();
  assert.ok(soloCanvas.height >= 250, "The solo court uses nearly the full height of a short landscape screen");
  assert.equal(await currentSeed.textContent(), "830003");
  assert.equal(await readTime(), soloTime);
  await shuffle.tap();
  const queued = await nextSeed.textContent();
  assert.match(queued, /^\d+$/);
  assert.notEqual(queued, "830003");
  assert.equal(await currentSeed.textContent(), "830003");
  assert.equal(await readTime(), soloTime, "Shuffling during a paused round leaves the current round intact");
  await start.tap();
  assert.equal(await currentSeed.textContent(), queued);
  assert.equal(await nextSeed.isHidden(), true);
  await pause.tap();
  const restartedTime = await readTime();
  await fullscreen.tap();
  await tabs.waitFor();
  assert.equal(await page.evaluate(() => document.fullscreenElement), null);
  assert.equal(await readTime(), restartedTime);

  await page.setViewportSize({width: 390, height: 784});
  await mode("duel");
  await page.locator("#rotate-hint").waitFor();
  assert.equal(await start.isDisabled(), true);
  assert.equal(await joystick.isHidden(), true);
  assert.equal(await page.locator("#arenas").isHidden(), true);

  for (const viewport of [{width: 568, height: 280}, {width: 691, height: 266}, {width: 844, height: 390}]) {
    await page.setViewportSize(viewport);
    await joystick.waitFor();
    await page.evaluate(() => scrollTo(0, 0));
    const [human, ai] = await arenas.evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
    const dock = await page.locator("#touch-controls").evaluate(node => node.getBoundingClientRect().toJSON());
    assert.ok(human.top <= 8 && Math.abs(human.top - ai.top) < 2 && human.right <= ai.left,
      "Landscape keeps both courts side by side at the top of the page");
    assert.ok(dock.right <= human.left && dock.top >= 0, "The controls sit to the left of the human court");
    assert.ok(Math.max(human.bottom, ai.bottom, dock.bottom) <= viewport.height, "The courts and controls fit the landscape viewport");
    assert.ok((await joystick.boundingBox()).width >= 112, "Landscape has a large touch target");
    const [humanCanvas, aiCanvas] = await arenas.locator("canvas").evaluateAll(nodes => nodes.map(canvas => {
      const {width, height} = canvas.getBoundingClientRect();
      return Math.min(height, width * canvas.height / canvas.width);
    }));
    assert.ok(humanCanvas >= viewport.height * .7, "The human court uses most of the available screen height");
    assert.ok(humanCanvas > aiCanvas * 1.5, "The human court is substantially larger than the live AI court");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  assert.equal(await page.locator("#rotate-hint").isHidden(), true);

  await page.locator("#model").selectOption("comparison-ppo");
  await page.evaluate(() => Object.defineProperty(document, "fullscreenEnabled", {value: false}));
  await fullscreen.tap();
  assert.equal(await page.evaluate(() => document.fullscreenElement), null);
  assert.equal(await fullscreen.textContent(), "退出全螢幕");
  assert.equal(await tabs.isHidden(), true);
  await shuffle.tap();
  const duelSeed = await currentSeed.textContent();
  assert.match(duelSeed, /^\d+$/);
  assert.notEqual(duelSeed, queued, "Shuffling before starting immediately changes the current seed");
  assert.equal(await nextSeed.isHidden(), true);
  await start.tap();
  await page.waitForFunction(() => document.querySelectorAll('.arena[data-status="running"]').length === 2);
  assert.equal(await currentSeed.textContent(), duelSeed);
  const [player, rival] = await arenas.locator("canvas").evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
  const stats = await arenas.first().locator(".hud").boundingBox();
  const pad = await joystick.boundingBox();
  const seed = await page.locator("#focus-seed").boundingBox();
  assert.ok(player.height >= 350 && player.height >= rival.height * 2, "Focused versus gives the player the main court");
  assert.ok(pad.x + pad.width <= player.left && pad.y > player.top, "The joystick stays at the lower left");
  assert.ok(player.right <= rival.left && stats.x >= player.right && stats.y >= rival.bottom,
    "The live AI and player score sit to the right of the main court");
  assert.ok(seed.y >= stats.y + stats.height && seed.y + seed.height <= 390, "Round seed fits below the scores");
  await waitForSteps(2);
  await page.setViewportSize({width: 390, height: 784});
  await page.locator("#rotate-hint").waitFor();
  assert.equal(await fullscreen.isVisible(), true, "Fullscreen can be exited with the phone held upright");
  assert.match(await page.locator("#rotate-message").textContent(), /回合已暫停/);
  const times = await page.locator("[data-chrono]").allTextContents();
  await page.waitForTimeout(300);
  assert.deepEqual(await page.locator("[data-chrono]").allTextContents(), times);

  await page.setViewportSize({width: 844, height: 390});
  await joystick.waitFor();
  assert.equal(await pause.textContent(), "繼續");
  assert.deepEqual(await page.locator("[data-chrono]").allTextContents(), times);
  await pause.tap();
  await waitForSteps(2);
  await fullscreen.tap();
  await tabs.waitFor();
  await mode("ai");
  assert.equal(await joystick.isHidden(), true);
  assert.equal(await fullscreen.isHidden(), true);
  assert.equal(await start.isVisible(), true);
  assert.deepEqual(errors, []);
  console.log("Mobile passed: touch control, landscape fit, fullscreen seed shuffling, and rotation pause/resume.");
} finally {
  await browser.close();
}
