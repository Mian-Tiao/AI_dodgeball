"""Validation and held-out evaluation use the same seeded conditions per policy."""

import statistics

import numpy as np
import torch

from .arena import ACTIONS, C, HZ, OBS_SIZE, Arena

# Seed families are disjoint from the training generator's range [1e9, 2^32).
VALIDATION_SEEDS = tuple(730_001 + i * 7919 for i in range(48))
TEST_SEEDS = tuple(830_003 + i * 6271 for i in range(160))
FOLLOWUP_VALIDATION = tuple(2_103_719 + i * 104729 for i in range(96))
FOLLOWUP_TEST = tuple(78_501_731 + i * 15485863 % 150_000_000 for i in range(256))
COMPARISON_VALIDATION = tuple(302_811_301 + i * 618887 for i in range(64))
COMPARISON_TEST = tuple(480_173_921 + i * 649969 for i in range(192))
VALIDATION_SETS = {"original": VALIDATION_SEEDS, "followup": FOLLOWUP_VALIDATION,
                   "comparison": COMPARISON_VALIDATION}
THRESHOLD = 12


def comparison_round_rng(seed):
    """Keep comparable training seed streams independent of sampling and updates."""
    return np.random.default_rng([seed, 419])


@torch.inference_mode()
def evaluate_policy(seeds, policy, device="cpu", max_seconds=C["maxSeconds"]):
    arenas = [Arena(seed, max_seconds=max_seconds) for seed in seeds]
    random = {seed: np.random.default_rng([seed, 2957]) for seed in seeds}
    returns = [0.0] * len(arenas)
    active = list(range(len(arenas)))
    while active:
        if isinstance(policy, str):
            actions = [
                int(random[arenas[i].seed].integers(len(ACTIONS))) if policy == "random" else 0
                for i in active
            ]
        elif not isinstance(policy, torch.nn.Module):
            actions = [policy(arenas[i]) for i in active]
        else:
            clearance = getattr(policy, "observation_size", OBS_SIZE) > OBS_SIZE
            states = np.asarray([arenas[i].observation(clearance) for i in active], dtype=np.float32)
            actions = policy(torch.as_tensor(states, device=device)).argmax(1).cpu().tolist()
        next_active = []
        for i, action in zip(active, actions):
            returns[i] += arenas[i].step(action)
            if not arenas[i].done:
                next_active.append(i)
        active = next_active
    return [
        {"seed": env.seed, "reward": reward, "end_x": env.x, "end_y": env.y, **env.info()}
        for env, reward in zip(arenas, returns)
    ]


def summarize(rows):
    seconds = [r["seconds"] for r in rows]
    return {
        "n": len(rows),
        "mean": statistics.fmean(seconds),
        "median": statistics.median(seconds),
        "max": max(seconds),
        "std": statistics.pstdev(seconds),
        "threshold_rate": statistics.fmean(t >= THRESHOLD for t in seconds),
        "clear_rate": statistics.fmean(not r["hit"] for r in rows),
        "move_rate": statistics.fmean(r["movement"] / r["ticks"] for r in rows),
        "edge_rate": statistics.fmean(r["edge_steps"] / r["ticks"] for r in rows),
        "idle_mean": statistics.fmean(r["longest_idle"] / HZ for r in rows),
    }
