"""Deterministic arena. The browser port is verified against this implementation."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

C = json.loads((Path(__file__).resolve().parents[1] / "web/arena.json").read_text())
WIDTH, HEIGHT, HZ = C["width"], C["height"], C["hz"]
LIMIT = C["maxSeconds"] * HZ
RADIUS = C["playerRadius"]
K = C["nearestBalls"]
OBS_SIZE = 10 + 9 * K
INV_SQRT2 = 1 / math.sqrt(2)
V_MAX = C["ballSpeed"] + C["ballSpeedGain"] + C["ballSpeedVariation"]
ACTIONS = (
    (0, 0), (0, -1), (0, 1), (-1, 0), (1, 0),
    (-INV_SQRT2, -INV_SQRT2), (INV_SQRT2, -INV_SQRT2),
    (-INV_SQRT2, INV_SQRT2), (INV_SQRT2, INV_SQRT2),
)
ACTION_NAMES = ("停止", "上", "下", "左", "右", "左上", "右上", "左下", "右下")
CLEARANCE_SIZE = OBS_SIZE + len(ACTIONS) * len(C["clearanceHorizons"])


def clamp(value, low, high):
    return max(low, min(high, value))


class ArenaRng:
    """Unsigned 32-bit LCG with the same integer arithmetic in both runtimes."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def random(self):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296


@dataclass(slots=True)
class Ball:
    x: float
    y: float
    vx: float
    vy: float
    radius: float


class Arena:
    round_limit = LIMIT

    def __init__(self, seed=0, max_seconds=C["maxSeconds"]):
        self.round_limit = max_seconds * HZ
        self.reset(seed)

    def reset(self, seed):
        self.rng = ArenaRng(seed)
        self.seed = seed & 0xFFFFFFFF
        self.x, self.y = WIDTH / 2, HEIGHT / 2
        self.vx = self.vy = 0.0
        self.tick = self.survived = self.next_spawn = 0
        self.moving = self.edge_steps = self.longest_idle = self.idle = 0
        self.spawn_count = 0
        self.balls = []
        self.done = self.hit = False
        return self

    @property
    def seconds(self):
        return self.survived / HZ

    @property
    def score(self):
        return self.survived * C["scorePerSecond"] // HZ

    @property
    def difficulty(self):
        return min(self.tick / LIMIT, 1)

    def spawn(self):
        random = self.rng.random
        edge = int(4 * random())
        lane = 0.05 + 0.9 * random()
        x, y = ((lane * WIDTH, 0), (WIDTH, lane * HEIGHT),
                (lane * WIDTH, HEIGHT), (0, lane * HEIGHT))[edge]
        target_type, u, v = random(), random(), random()
        if target_type < 0.42:
            tx, ty = WIDTH * (0.35 + 0.30 * u), HEIGHT * (0.35 + 0.30 * v)
        elif target_type < 0.67:
            tx = WIDTH * (0.007 + 0.05 * u if u < 0.5 else 0.943 + 0.05 * u)
            ty = HEIGHT * (0.008 + 0.07 * v if v < 0.5 else 0.922 + 0.07 * v)
        else:
            tx, ty = WIDTH * (0.03 + 0.94 * u), HEIGHT * (0.03 + 0.94 * v)
        dx, dy = tx - x, ty - y
        length = math.sqrt(dx * dx + dy * dy)
        speed = (C["ballSpeed"] + C["ballSpeedGain"] * self.difficulty
                 + C["ballSpeedVariation"] * random())
        radius = C["ballRadius"] + C["ballRadiusVariation"] * random()
        self.balls.append(Ball(x, y, dx * speed / length, dy * speed / length, radius))
        self.spawn_count += 1
        interval = C["spawnTicks"] - (C["spawnTicks"] - C["minimumSpawnTicks"]) * self.difficulty
        self.next_spawn = self.tick + max(C["minimumSpawnTicks"], math.floor(interval + 0.5))

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset a completed round before stepping it.")
        if self.tick == self.next_spawn:
            self.spawn()
        ax, ay = ACTIONS[action]
        x, y = self.x, self.y
        self.x = clamp(x + ax * C["playerSpeed"] / HZ, RADIUS, WIDTH - RADIUS)
        self.y = clamp(y + ay * C["playerSpeed"] / HZ, RADIUS, HEIGHT - RADIUS)
        dx, dy = self.x - x, self.y - y
        self.vx, self.vy = dx * HZ, dy * HZ
        active = dx != 0 or dy != 0
        self.moving += int(active)
        self.idle = 0 if active else self.idle + 1
        self.longest_idle = max(self.longest_idle, self.idle)
        boundary = min(self.x, WIDTH - self.x, self.y, HEIGHT - self.y)
        edge_ratio = max(0, 1 - (boundary - RADIUS) / C["edgeBuffer"])
        self.edge_steps += int(edge_ratio > 0)

        live_balls = []
        for ball in self.balls:
            rel_x, rel_y = ball.x - x, ball.y - y
            bx, by = ball.vx / HZ, ball.vy / HZ
            rel_dx, rel_dy = bx - dx, by - dy
            length2 = rel_dx * rel_dx + rel_dy * rel_dy
            t = clamp(-(rel_x * rel_dx + rel_y * rel_dy) / length2, 0, 1) if length2 else 0
            distance2 = (rel_x + t * rel_dx) ** 2 + (rel_y + t * rel_dy) ** 2
            if distance2 <= (ball.radius + RADIUS) ** 2:
                self.hit = True
            ball.x += bx
            ball.y += by
            if (-ball.radius <= ball.x <= WIDTH + ball.radius
                    and -ball.radius <= ball.y <= HEIGHT + ball.radius):
                live_balls.append(ball)
        self.balls = live_balls
        self.tick += 1
        if self.hit:
            self.done = True
            return C["hitReward"]
        self.survived += 1
        self.done = self.tick == self.round_limit
        return C["stepReward"] - C["edgeTax"] * edge_ratio + (C["finishBonus"] if self.done else 0)

    def observation(self, clearance=False):
        x, y = self.x, self.y
        features = [
            2 * x / WIDTH - 1, 2 * y / HEIGHT - 1,
            self.vx / C["playerSpeed"], self.vy / C["playerSpeed"],
            x / WIDTH, (WIDTH - x) / WIDTH, y / HEIGHT, (HEIGHT - y) / HEIGHT,
            self.difficulty, (self.next_spawn - self.tick) / C["spawnTicks"],
        ]
        nearby = sorted(self.balls, key=lambda b: (b.x - x) ** 2 + (b.y - y) ** 2)[:K]
        for ball in nearby:
            dx, dy = ball.x - x, ball.y - y
            speed2 = ball.vx * ball.vx + ball.vy * ball.vy
            t = clamp(-(dx * ball.vx + dy * ball.vy) / speed2, 0, 1)
            features.extend((
                1, clamp(dx / WIDTH, -1, 1), clamp(dy / HEIGHT, -1, 1),
                ball.vx / V_MAX, ball.vy / V_MAX, ball.radius / (C["ballRadius"] + C["ballRadiusVariation"]),
                t, clamp((dx + t * ball.vx) / 120, -1, 1), clamp((dy + t * ball.vy) / 120, -1, 1),
            ))
        features.extend([0] * (9 * (K - len(nearby))))
        if clearance:
            features.extend(self.clearance_features())
        return features

    def clearance_features(self):
        """Local observations of visible trajectories, grouped by candidate action."""
        x, y = self.x, self.y
        contacts = [(b.x - x, b.y - y, b.vx, b.vy, b.radius + RADIUS) for b in self.balls]
        for ax, ay in ACTIONS:
            for horizon in C["clearanceHorizons"]:
                dx = clamp(x + ax * C["playerSpeed"] * horizon, RADIUS, WIDTH - RADIUS) - x
                dy = clamp(y + ay * C["playerSpeed"] * horizon, RADIUS, HEIGHT - RADIUS) - y
                nearest = 1.0
                for rx, ry, vx, vy, radii in contacts:
                    ux, uy = vx * horizon - dx, vy * horizon - dy
                    length2 = ux * ux + uy * uy
                    t = clamp(-(rx * ux + ry * uy) / length2, 0, 1) if length2 else 0
                    sx, sy = rx + t * ux, ry + t * uy
                    nearest = min(nearest, (math.sqrt(sx * sx + sy * sy) - radii) / 100)
                yield max(-1, nearest)

    def info(self):
        return {
            "seconds": self.seconds, "score": self.score, "difficulty": self.difficulty,
            "balls": len(self.balls), "movement": self.moving, "edge_steps": self.edge_steps,
            "longest_idle": self.longest_idle, "hit": self.hit, "ticks": self.tick,
        }
