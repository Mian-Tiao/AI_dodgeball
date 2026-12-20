"""Check Gymnasium, continuous collision and Python/JS trajectory parity."""

import json
import math
import random
import subprocess

import numpy as np
from gymnasium.utils.env_checker import check_env

from dodge.arena import C, HZ, LIMIT, RADIUS, Arena, Ball
from dodge.env import DodgeEnv


def snapshot(a, reward):
    return [reward, a.tick, a.seconds, a.score, a.difficulty, a.moving, a.edge_steps,
            a.longest_idle, a.hit, a.done, a.rng.state, a.spawn_count, a.x, a.y, len(a.balls),
            *(value for b in a.balls for value in (b.x, b.y, b.vx, b.vy, b.radius)),
            *np.asarray(a.observation(True), dtype=np.float32).tolist()]


def main():
    check_env(DodgeEnv(), skip_render_check=True)
    check_env(DodgeEnv(max_seconds=C["extendedSeconds"], clearance=True), skip_render_check=True)
    a = Arena()
    a.next_spawn = 99
    a.balls = [Ball(a.x - 40, a.y, 100 * HZ, 0, 8)]
    assert a.step(0) == C["hitReward"] and a.hit and a.seconds == 0
    a.reset(42)
    a.next_spawn = LIMIT + 1
    for _ in range(LIMIT - 1):
        assert a.step(0) == C["stepReward"]
    assert a.step(0) == C["stepReward"] + C["finishBonus"] and a.done and not a.hit
    assert a.seconds == C["maxSeconds"] and a.score == 2400
    a.reset(3)
    a.next_spawn = LIMIT + 1
    for _ in range(80):
        a.step(5)
    assert math.isclose(a.x, RADIUS) and math.isclose(a.y, RADIUS)
    assert a.step(5) == C["stepReward"] - C["edgeTax"]

    standard = Arena(50)
    extended = Arena(50, C["extendedSeconds"])
    for arena in (standard, extended):
        arena.next_spawn = extended.round_limit + 1
    for _ in range(LIMIT - 1):
        assert standard.step(0) == extended.step(0)
        assert standard.observation() == extended.observation()
    standard.step(0)
    extended.step(0)
    assert standard.done and not extended.done and standard.score == extended.score
    assert standard.observation() == extended.observation() and extended.difficulty == 1
    while not extended.done:
        extended.step(0)
    assert extended.difficulty == 1 and extended.seconds == C["extendedSeconds"]
    assert extended.score == C["extendedSeconds"] * C["scorePerSecond"]

    fixtures, expected = [], []
    modes = [(seed, safe, C["maxSeconds"]) for seed in (0, 1, 17, 42, 5070, 0x80000000, 0xFFFFFFFF)
             for safe in (False, True)]
    modes.extend((seed, True, C["extendedSeconds"]) for seed in (32, 65535, 20261220))
    for seed, safe, seconds in modes:
        a = Arena(seed, seconds)
        rng = random.Random(seed)
        actions, states = [], [snapshot(a, 0)]
        while not a.done:
            if safe:
                for ball in a.balls:
                    ball.radius = -RADIUS
            action = rng.randrange(9)
            actions.append(action)
            states.append(snapshot(a, a.step(action)))
        fixtures.append({"seed": seed, "actions": actions, "safe": safe, "max_seconds": seconds})
        expected.append(states)
    proc = subprocess.run(
        ["node", "tests/parity.mjs"], input=json.dumps(fixtures),
        capture_output=True, text=True, check=True,
    )
    actual = json.loads(proc.stdout)
    assert len(actual) == len(expected)
    frame_count = 0
    for left, right in zip(expected, actual):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
            frame_count += 1
    print(f"Gymnasium, swept collision, rewards, wall clamp, and {frame_count:,} Python/JS frames passed.")


if __name__ == "__main__":
    main()
