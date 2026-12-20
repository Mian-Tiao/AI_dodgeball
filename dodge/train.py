"""Batched Double DQN rollouts with independent validation and resumable snapshots."""

import argparse
import csv
import hashlib
import json
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .arena import ACTIONS, C, CLEARANCE_SIZE, OBS_SIZE
from .env import DodgeEnv
from .evaluation import VALIDATION_SETS, comparison_round_rng, evaluate_policy, summarize
from .model import QNetwork, Replay

CONFIG = {
    "gamma": 0.99, "learning_rate": 0.00045, "batch_size": 128, "replay_capacity": 65_536,
    "warmup": 2048, "epsilon_initial": 1.0, "epsilon_final": 0.06, "epsilon_decay": 100_000,
    "target_every_updates": 300, "validation_interval": 10_000,
}
EPISODE_FIELDS = (
    "episode", "step", "seed", "reward", "loss", "seconds", "epsilon", "movement",
    "edge_steps", "longest_idle", "hit", "ticks",
)
VALIDATION_FIELDS = (
    "step", "reward", "n", "mean", "median", "max", "std", "threshold_rate", "clear_rate",
    "move_rate", "edge_rate", "idle_mean",
)


def torch_save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def csv_writer(path, fields):
    write_header = not path.exists() or not path.stat().st_size
    file = path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
    if write_header:
        writer.writeheader()
        file.flush()
    return file, writer


def rewind_log(path, step):
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["step"]) <= step]
    if fields is None:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def choose_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Check the PyTorch wheel and driver.")
    return requested


def record_n_step(replay, pending, state, actions, rewards, next_states, terminals, horizon, gamma):
    ready = []
    for index, (action, reward, next_state, terminal) in enumerate(zip(actions, rewards, next_states, terminals)):
        queue = pending[index]
        queue.append((state[index].copy(), action, reward))
        while len(queue) >= horizon or (terminal and queue):
            start_state, start_action, _ = queue[0]
            discounted = sum(gamma ** i * item[2] for i, item in enumerate(queue))
            ready.append((start_state, start_action, discounted, next_state, terminal))
            queue.popleft()
    if ready:
        replay.add(*zip(*ready))


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"PyTorch {torch.__version__} | {device}: {label}", flush=True)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "resume.pt"
    metadata = run / "config.json"
    timing_path = run / "timing.json"
    if metadata.exists() and not args.resume:
        raise SystemExit("Run directory already exists. Use --resume or choose a new --run.")
    rollouts = 1 if args.render else args.envs
    config = {**CONFIG, "rollouts": rollouts, "seed": args.seed, "device": device,
              "device_name": label, "pytorch": str(torch.__version__), "early_at": args.early_at,
              "mid_at": args.mid_at, "planned_steps": args.steps,
              "learning_rate": args.lr, "epsilon_initial": args.epsilon_start,
              "epsilon_final": args.epsilon_end, "epsilon_decay": args.epsilon_decay,
              "validation_interval": args.validate_every, "max_seconds": args.max_seconds,
              "validation_set": args.validation_set, "gamma": args.gamma,
              "clearance_features": args.clearance_features, "n_step": args.n_step,
              "target_tau": args.target_tau, "algorithm": args.algorithm}
    if args.warm_start:
        origin = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        config.update({
            "parent_path": str(args.warm_start),
            "parent_step": int(origin.get("total_step", origin["step"])),
            "parent_run_step": int(origin["step"]),
            "parent_sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest(),
        })
    else:
        origin = None
    size = CLEARANCE_SIZE if args.clearance_features else OBS_SIZE
    online, target = QNetwork(size).to(device), QNetwork(size).to(device)
    if origin is not None:
        online.initialize_from(origin["weights"])
    target.load_state_dict(online.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=args.lr)
    replay = Replay(CONFIG["replay_capacity"], size)
    rng = np.random.default_rng(args.seed)
    round_rng = comparison_round_rng(args.seed) if args.validation_set == "comparison" else rng
    envs = [DodgeEnv("human" if args.render else None, args.max_seconds, args.clearance_features)
            for _ in range(rollouts)]
    seeds = VALIDATION_SETS[args.validation_set]
    steps = updates = episode = 0
    best = -1.0
    best_step = 0
    last_validation = -1
    sums = np.zeros((rollouts, 3))
    pending = [deque() for _ in range(rollouts)]

    def new_seed():
        return int(round_rng.integers(1_000_000_000, 2**32))

    def save_model(name, metric=None):
        torch_save({"weights": online.state_dict(), "step": steps, "validation_mean": metric,
                    "total_step": steps + config.get("parent_step", 0), "algorithm": args.algorithm},
                   run / f"{name}.pt")

    def save_resume():
        torch_save({
            "online": online.state_dict(), "target": target.state_dict(),
            "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
            "round_rng": round_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(), "replay": replay,
            "arenas": [env.arena for env in envs], "sums": sums, "config": config,
            "pending": pending,
            "steps": steps, "updates": updates, "episode": episode, "best": best,
            "best_step": best_step, "last_validation": last_validation,
        }, checkpoint)

    if args.resume:
        # The full snapshot is a local file created by this trainer.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        prior = saved["config"]
        added_defaults = {"max_seconds": C["maxSeconds"], "validation_set": "original",
                          "clearance_features": False, "n_step": 1, "target_tau": 0.0,
                          "algorithm": "double-dqn"}
        immutable = (*CONFIG, "rollouts", "seed", "early_at", "mid_at", *added_defaults)
        if any(prior.get(key, added_defaults.get(key)) != config[key] for key in immutable):
            raise SystemExit("Resume requires the same training and evaluation parameters.")
        config.update({key: value for key, value in prior.items() if key.startswith("parent_")})
        online.load_state_dict(saved["online"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        if round_rng is not rng:
            round_rng.bit_generator.state = saved["round_rng"]
        torch.set_rng_state(saved["torch_rng"])
        replay, sums = saved["replay"], saved["sums"]
        pending = saved.get("pending", pending)
        steps, updates, episode = saved["steps"], saved["updates"], saved["episode"]
        best, best_step, last_validation = saved["best"], saved["best_step"], saved["last_validation"]
        for env, arena in zip(envs, saved["arenas"]):
            env.arena = arena
        rewind_log(run / "episodes.csv", steps)
        rewind_log(run / "validation.csv", steps)
        print(f"Resuming at {steps:,} transitions and episode {episode:,}", flush=True)
    else:
        for env in envs:
            env.reset(seed=new_seed())
        save_model("initial" if origin is not None else "untrained")
    states = np.asarray([env.observe() for env in envs])
    metadata.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_file, log = csv_writer(run / "episodes.csv", EPISODE_FIELDS)
    val_file, validation = csv_writer(run / "validation.csv", VALIDATION_FIELDS)
    start = time.perf_counter()
    initial_steps = steps
    timings = ([row for row in json.loads(timing_path.read_text(encoding="utf-8")) if row["step"] <= steps]
               if args.resume and timing_path.exists() else [])
    elapsed_before = timings[-1]["elapsed_seconds"] if timings else 0.0
    stop = False

    def request_stop(_signal, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, request_stop)

    def validate():
        nonlocal best, best_step, last_validation
        rows = evaluate_policy(seeds, online, device, max_seconds=args.max_seconds)
        stats = summarize(rows)
        validation.writerow({"step": steps, "reward": np.mean([r["reward"] for r in rows]), **stats})
        val_file.flush()
        if stats["mean"] > best:
            best, best_step = stats["mean"], steps
            save_model("best", best)
        save_model("latest", stats["mean"])
        if "parent_step" in config:
            save_model(f"step_{steps:07d}", stats["mean"])
        last_validation = steps
        log_file.flush()
        save_resume()
        duration = time.perf_counter() - start
        timings.append({"step": steps, "elapsed_seconds": elapsed_before + duration})
        timing_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        print(f"step={steps:>7,} episodes={episode:>5,} validation={stats['mean']:.2f}s "
              f"best={best:.2f}s@{best_step:,} pace={(steps-initial_steps)/max(duration, 0.01):.0f}/s",
              flush=True)

    try:
        if last_validation < 0:
            validate()
        while steps < args.steps and not stop:
            count = min(rollouts, args.steps - steps)
            drop = args.epsilon_start - args.epsilon_end
            epsilon = max(args.epsilon_end, args.epsilon_start - drop * steps / args.epsilon_decay)
            actions = rng.integers(len(ACTIONS), size=count)
            greedy = np.flatnonzero(rng.random(count) >= epsilon)
            if len(greedy):
                with torch.inference_mode():
                    batch = torch.as_tensor(states[greedy], device=device)
                    actions[greedy] = online(batch).argmax(1).cpu().numpy()

            transitions = [env.step(action) for env, action in zip(envs, actions)]
            next_states, rewards, terminals, _, infos = zip(*transitions)
            if args.n_step == 1:
                replay.add(states[:count], actions, rewards, next_states, terminals)
            else:
                record_n_step(replay, pending, states, actions, rewards, next_states, terminals,
                              args.n_step, args.gamma)
            sums[:count, 0] += rewards
            steps += count
            if replay.size >= CONFIG["warmup"]:
                s, a, r, ns, terminal = replay.sample(rng, CONFIG["batch_size"], device)
                q = online(s).gather(1, a[:, None]).squeeze(1)
                with torch.no_grad():
                    target_values = target(ns)
                    if args.algorithm == "dqn":
                        next_q = target_values.max(1).values
                    else:
                        next_actions = online(ns).argmax(1, keepdim=True)
                        next_q = target_values.gather(1, next_actions).squeeze(1)
                    expected = r + args.gamma ** args.n_step * (1 - terminal) * next_q
                loss = F.smooth_l1_loss(q, expected)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                optimizer.step()
                updates += 1
                sums[:count, 1] += loss.detach().item()
                sums[:count, 2] += 1
                if args.target_tau:
                    with torch.no_grad():
                        for slow, current in zip(target.parameters(), online.parameters()):
                            slow.lerp_(current, args.target_tau)
                elif updates % config["target_every_updates"] == 0:
                    target.load_state_dict(online.state_dict())
            states[:count] = next_states
            for index, (done, info) in enumerate(zip(terminals, infos)):
                if done:
                    episode += 1
                    reward, loss_total, loss_count = sums[index]
                    log.writerow({
                        **info, "episode": episode, "step": steps, "seed": envs[index].arena.seed,
                        "reward": reward, "loss": loss_total / loss_count if loss_count else "",
                        "epsilon": epsilon,
                    })
                    sums[index] = 0
                    states[index], _ = envs[index].reset(seed=new_seed())
            if steps - count < args.early_at <= steps:
                save_model("early")
            if steps - count < args.mid_at <= steps:
                save_model("mid")
            if steps // args.validate_every > last_validation // args.validate_every:
                validate()
            if args.render and envs[0].render_closed:
                stop = True
        if steps != last_validation:
            validate()
        print(f"{'Stopped with resume snapshot' if stop else 'Training complete'}: {run}", flush=True)
    finally:
        log_file.close()
        val_file.close()
        for env in envs:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/main")
    parser.add_argument("--steps", type=int, default=240_000)
    parser.add_argument("--early-at", type=int, default=20_000)
    parser.add_argument("--mid-at", type=int, default=110_000)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=5070)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--warm-start", type=Path, help="Initialize weights from a saved model in a new run.")
    parser.add_argument("--lr", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--gamma", type=float, default=CONFIG["gamma"])
    parser.add_argument("--epsilon-start", type=float, default=CONFIG["epsilon_initial"])
    parser.add_argument("--epsilon-end", type=float, default=CONFIG["epsilon_final"])
    parser.add_argument("--epsilon-decay", type=int, default=CONFIG["epsilon_decay"])
    parser.add_argument("--validate-every", type=int, default=CONFIG["validation_interval"])
    parser.add_argument("--max-seconds", type=int, choices=[C["maxSeconds"], C["extendedSeconds"]],
                        default=C["maxSeconds"])
    parser.add_argument("--validation-set", choices=VALIDATION_SETS, default="original")
    parser.add_argument("--clearance-features", action="store_true",
                        help="Add predicted clearances for visible balls at three short horizons.")
    parser.add_argument("--n-step", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--target-tau", type=float, default=0.0,
                        help="Soft target-network update per gradient step. Zero uses hard synchronization.")
    parser.add_argument("--algorithm", choices=["dqn", "double-dqn"], default="double-dqn")
    args = parser.parse_args()
    if not 0 < args.early_at < args.mid_at or not 0 < args.envs <= 128 or args.steps <= 0:
        parser.error("Require positive steps, 1–128 environments and 0 < early-at < mid-at.")
    if (not 0 < args.epsilon_end <= args.epsilon_start <= 1 or args.epsilon_decay <= 0
            or not 0 < args.gamma < 1 or not 0 < args.lr or args.validate_every <= 0
            or not 0 <= args.target_tau <= 1):
        parser.error("Invalid epsilon, discount, learning rate, or validation cadence.")
    if args.resume and args.warm_start:
        parser.error("Use --warm-start for a new run or --resume for a full snapshot.")
    train(args)


if __name__ == "__main__":
    main()
