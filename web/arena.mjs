export const ACTION_NAMES = ["停止", "上", "下", "左", "右", "左上", "右上", "左下", "右下"];
const diagonal = 1 / Math.sqrt(2);
const ACTIONS = [
  [0, 0], [0, -1], [0, 1], [-1, 0], [1, 0],
  [-diagonal, -diagonal], [diagonal, -diagonal], [-diagonal, diagonal], [diagonal, diagonal],
];
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

export class Arena {
  constructor(config, seed, maxSeconds = config.maxSeconds) {
    this.config = config;
    this.maxSeconds = maxSeconds;
    this.limit = maxSeconds * config.hz;
    this.difficultyLimit = config.maxSeconds * config.hz;
    this.velocityMax = config.ballSpeed + config.ballSpeedGain + config.ballSpeedVariation;
    this.reset(seed);
  }

  reset(seed) {
    this.seed = seed >>> 0;
    this.rng = this.seed;
    this.x = this.config.width / 2;
    this.y = this.config.height / 2;
    this.vx = this.vy = 0;
    this.tick = this.survived = this.nextSpawn = this.spawnCount = 0;
    this.movement = this.edgeSteps = this.longestIdle = this.idle = 0;
    this.balls = [];
    this.hit = this.done = false;
  }

  random() {
    this.rng = (Math.imul(this.rng, 1664525) + 1013904223) >>> 0;
    return this.rng / 4294967296;
  }

  get seconds() { return this.survived / this.config.hz; }
  get score() { return Math.floor(this.survived * this.config.scorePerSecond / this.config.hz); }
  get difficulty() { return Math.min(1, this.tick / this.difficultyLimit); }

  spawn() {
    const c = this.config;
    const edge = Math.floor(4 * this.random());
    const lane = 0.05 + 0.9 * this.random();
    const [x, y] = [
      [lane * c.width, 0], [c.width, lane * c.height],
      [lane * c.width, c.height], [0, lane * c.height],
    ][edge];
    const targetType = this.random(), u = this.random(), v = this.random();
    let tx, ty;
    if (targetType < 0.42) {
      tx = c.width * (0.35 + 0.30 * u);
      ty = c.height * (0.35 + 0.30 * v);
    } else if (targetType < 0.67) {
      tx = c.width * (u < 0.5 ? 0.007 + 0.05 * u : 0.943 + 0.05 * u);
      ty = c.height * (v < 0.5 ? 0.008 + 0.07 * v : 0.922 + 0.07 * v);
    } else {
      tx = c.width * (0.03 + 0.94 * u);
      ty = c.height * (0.03 + 0.94 * v);
    }
    const dx = tx - x, dy = ty - y;
    const length = Math.sqrt(dx * dx + dy * dy);
    const speed = c.ballSpeed + c.ballSpeedGain * this.difficulty + c.ballSpeedVariation * this.random();
    const radius = c.ballRadius + c.ballRadiusVariation * this.random();
    this.balls.push({x, y, vx: dx * speed / length, vy: dy * speed / length, radius});
    this.spawnCount++;
    const interval = c.spawnTicks - (c.spawnTicks - c.minimumSpawnTicks) * this.difficulty;
    this.nextSpawn = this.tick + Math.max(c.minimumSpawnTicks, Math.floor(interval + 0.5));
  }

  step(action) {
    if (this.done) throw new Error("Reset a completed round before stepping it.");
    const c = this.config;
    if (this.tick === this.nextSpawn) this.spawn();
    const [ax, ay] = ACTIONS[action];
    const {x, y} = this;
    this.x = clamp(x + ax * c.playerSpeed / c.hz, c.playerRadius, c.width - c.playerRadius);
    this.y = clamp(y + ay * c.playerSpeed / c.hz, c.playerRadius, c.height - c.playerRadius);
    const dx = this.x - x, dy = this.y - y;
    this.vx = dx * c.hz;
    this.vy = dy * c.hz;
    const active = dx !== 0 || dy !== 0;
    this.movement += Number(active);
    this.idle = active ? 0 : this.idle + 1;
    this.longestIdle = Math.max(this.longestIdle, this.idle);
    const boundary = Math.min(this.x, c.width - this.x, this.y, c.height - this.y);
    const edgeRatio = Math.max(0, 1 - (boundary - c.playerRadius) / c.edgeBuffer);
    this.edgeSteps += Number(edgeRatio > 0);
    const liveBalls = [];
    for (const ball of this.balls) {
      const relX = ball.x - x, relY = ball.y - y;
      const bx = ball.vx / c.hz, by = ball.vy / c.hz;
      const relDx = bx - dx, relDy = by - dy;
      const length2 = relDx * relDx + relDy * relDy;
      const t = length2 ? clamp(-(relX * relDx + relY * relDy) / length2, 0, 1) : 0;
      const distance2 = (relX + t * relDx) ** 2 + (relY + t * relDy) ** 2;
      if (distance2 <= (ball.radius + c.playerRadius) ** 2) this.hit = true;
      ball.x += bx;
      ball.y += by;
      if (ball.x >= -ball.radius && ball.x <= c.width + ball.radius &&
          ball.y >= -ball.radius && ball.y <= c.height + ball.radius) liveBalls.push(ball);
    }
    this.balls = liveBalls;
    this.tick++;
    if (this.hit) {
      this.done = true;
      return c.hitReward;
    }
    this.survived++;
    this.done = this.tick === this.limit;
    return c.stepReward - c.edgeTax * edgeRatio + (this.done ? c.finishBonus : 0);
  }

  observation(clearance = false) {
    const c = this.config;
    const {x, y} = this;
    const features = [
      2 * x / c.width - 1, 2 * y / c.height - 1,
      this.vx / c.playerSpeed, this.vy / c.playerSpeed,
      x / c.width, (c.width - x) / c.width, y / c.height, (c.height - y) / c.height,
      this.difficulty, (this.nextSpawn - this.tick) / c.spawnTicks,
    ];
    const distance2 = ball => (ball.x - x) ** 2 + (ball.y - y) ** 2;
    const nearby = this.balls.slice().sort((a, b) => distance2(a) - distance2(b)).slice(0, c.nearestBalls);
    for (const ball of nearby) {
      const dx = ball.x - x, dy = ball.y - y;
      const speed2 = ball.vx * ball.vx + ball.vy * ball.vy;
      const t = clamp(-(dx * ball.vx + dy * ball.vy) / speed2, 0, 1);
      features.push(
        1, clamp(dx / c.width, -1, 1), clamp(dy / c.height, -1, 1),
        ball.vx / this.velocityMax, ball.vy / this.velocityMax, ball.radius / (c.ballRadius + c.ballRadiusVariation),
        t, clamp((dx + t * ball.vx) / 120, -1, 1), clamp((dy + t * ball.vy) / 120, -1, 1),
      );
    }
    const baseSize = 10 + 9 * c.nearestBalls;
    while (features.length < baseSize) features.push(0);
    if (clearance) features.push(...this.clearanceFeatures());
    return Float32Array.from(features);
  }

  clearanceFeatures() {
    const c = this.config, {x, y} = this;
    const features = [];
    for (const [ax, ay] of ACTIONS) {
      for (const horizon of c.clearanceHorizons) {
        const dx = clamp(x + ax * c.playerSpeed * horizon, c.playerRadius, c.width - c.playerRadius) - x;
        const dy = clamp(y + ay * c.playerSpeed * horizon, c.playerRadius, c.height - c.playerRadius) - y;
        let nearest = 1;
        for (const ball of this.balls) {
          const rx = ball.x - x, ry = ball.y - y;
          const ux = ball.vx * horizon - dx, uy = ball.vy * horizon - dy;
          const length2 = ux * ux + uy * uy;
          const t = length2 ? clamp(-(rx * ux + ry * uy) / length2, 0, 1) : 0;
          const sx = rx + t * ux, sy = ry + t * uy;
          nearest = Math.min(nearest, (Math.sqrt(sx * sx + sy * sy) - (ball.radius + c.playerRadius)) / 100);
        }
        features.push(Math.max(-1, nearest));
      }
    }
    return features;
  }
}
