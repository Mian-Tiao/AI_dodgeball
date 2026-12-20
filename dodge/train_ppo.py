"""Train a categorical PPO policy on the same Gymnasium arena as both Q learners."""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .arena import C, CLEARANCE_SIZE
from .env import DodgeEnv
from .evaluation import COMPARISON_VALIDATION, comparison_round_rng, evaluate_policy, summarize
from .model import ActorCritic
from .train import EPISODE_FIELDS, VALIDATION_FIELDS, choose_device, csv_writer, rewind_log, torch_save

PPO = {
    "gamma": 0.99, "gae_lambda": 0.95, "clip_ratio": 0.2, "value_coefficient": 0.5,
    "batch_size": 256, "epochs": 6, "rollout_steps": 125, "gradient_norm": 0.5,
    "learning_rate": 0.0003, "learning_rate_end": 0.00012,
    "entropy_initial": 0.01, "entropy_final": 0.002,
}
UPDATE_FIELDS = ("step", "loss", "policy_loss", "value_loss", "entropy", "learning_rate", "entropy_coefficient")


def gae(rewards, values, terminals, final_value, gamma, trace_decay):
    advantage = np.empty_like(rewards)
    recent = np.zeros_like(final_value)
    next_value = final_value
    for index in range(len(rewards) - 1, -1, -1):
        continuation = 1 - terminals[index]
        residual = rewards[index] + gamma * next_value * continuation - values[index]
        recent = residual + gamma * trace_decay * continuation * recent
        advantage[index] = recent
        next_value = values[index]
    return advantage, advantage + values


def update(model, optimizer, data, rng, device, entropy_coefficient):
    states, actions, old_logp, advantage, returns = data
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    arrays = [torch.as_tensor(x, device=device) for x in (states, actions, old_logp, advantage, returns)]
    measurements = []
    for _ in range(PPO["epochs"]):
        ordering = rng.permutation(len(states))
        for start in range(0, len(states), PPO["batch_size"]):
            indices = torch.as_tensor(ordering[start:start + PPO["batch_size"]], device=device)
            state, action, logp_before, adv, target = [array[indices] for array in arrays]
            logits, value = model.policy_value(state)
            distribution = Categorical(logits=logits)
            ratio = (distribution.log_prob(action) - logp_before).exp()
            clipped = ratio.clamp(1 - PPO["clip_ratio"], 1 + PPO["clip_ratio"])
            policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            value_loss = (value - target).square().mean() / 2
            entropy = distribution.entropy().mean()
            loss = policy_loss + PPO["value_coefficient"] * value_loss - entropy_coefficient * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), PPO["gradient_norm"])
            optimizer.step()
            measurements.append(torch.stack([loss, policy_loss, value_loss, entropy]).detach())
    means = torch.stack(measurements).mean(0).cpu().tolist()
    return dict(zip(UPDATE_FIELDS[1:5], means))


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    metadata, resume_path, timing_path = (run / name for name in ("config.json", "resume.pt", "timing.json"))
    config = {**PPO, "algorithm": "ppo", "rollouts": args.envs, "seed": args.seed, "device": device,
              "device_name": label, "pytorch": str(torch.__version__), "planned_steps": args.steps,
              "max_seconds": C["extendedSeconds"], "clearance_features": True,
              "validation_interval": args.validate_every, "validation_set": "comparison"}
    if metadata.exists() and not args.resume:
        raise SystemExit("Run directory already exists. Use --resume or choose a new --run.")
    print(f"PyTorch {torch.__version__} | PPO | {device}: {label}", flush=True)
    model = ActorCritic(CLEARANCE_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PPO["learning_rate"], eps=1e-5)
    sampler = np.random.default_rng(args.seed)
    round_rng = comparison_round_rng(args.seed)
    envs = [DodgeEnv(max_seconds=C["extendedSeconds"], clearance=True) for _ in range(args.envs)]
    steps = episode = 0
    best = -1.0
    accumulated = np.zeros(args.envs, np.float64)
    timings = []

    def new_seed():
        return int(round_rng.integers(1_000_000_000, 2**32))

    def save_model(name, metric=None):
        torch_save({"weights": model.state_dict(), "step": steps, "total_step": steps, "algorithm": "ppo",
                    "validation_mean": metric}, run / f"{name}.pt")

    if args.resume:
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if any(saved["config"][key] != value for key, value in config.items() if key not in ("device", "device_name")):
            raise SystemExit("Resume requires the same training and evaluation parameters.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        sampler.bit_generator.state = saved["sampler"]
        round_rng.bit_generator.state = saved["round_rng"]
        steps, episode, best = saved["steps"], saved["episode"], saved["best"]
        accumulated = saved["accumulated"]
        for env, arena in zip(envs, saved["arenas"]):
            env.arena = arena
        for file in ("episodes.csv", "validation.csv", "updates.csv"):
            rewind_log(run / file, steps)
        if timing_path.exists():
            timings = [row for row in json.loads(timing_path.read_text(encoding="utf-8")) if row["step"] <= steps]
    else:
        for env in envs:
            env.reset(seed=new_seed())
        save_model("untrained")
    states = np.asarray([env.observe() for env in envs])
    metadata.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_file, log = csv_writer(run / "episodes.csv", EPISODE_FIELDS)
    val_file, validation = csv_writer(run / "validation.csv", VALIDATION_FIELDS)
    update_file, update_log = csv_writer(run / "updates.csv", UPDATE_FIELDS)
    elapsed_before = timings[-1]["elapsed_seconds"] if timings else 0.0
    started = time.perf_counter()
    initial_steps = steps
    stopping = False

    def interrupt(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interrupt)

    def validate():
        nonlocal best
        rows = evaluate_policy(COMPARISON_VALIDATION, model, device, C["extendedSeconds"])
        stats = summarize(rows)
        validation.writerow({"step": steps, "reward": np.mean([r["reward"] for r in rows]), **stats})
        val_file.flush()
        log_file.flush()
        update_file.flush()
        if stats["mean"] > best:
            best = stats["mean"]
            save_model("best", best)
        save_model("latest", stats["mean"])
        torch_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": steps,
            "best": best, "episode": episode, "accumulated": accumulated,
            "arenas": [env.arena for env in envs], "config": config, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            "sampler": sampler.bit_generator.state, "round_rng": round_rng.bit_generator.state,
        }, resume_path)
        duration = time.perf_counter() - started
        timings.append({"step": steps, "elapsed_seconds": elapsed_before + duration})
        timing_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        print(f"step={steps:>7,} episodes={episode:>5,} validation={stats['mean']:.2f}s "
              f"best={best:.2f}s pace={(steps-initial_steps)/max(duration, 0.01):.0f}/s", flush=True)

    try:
        if not args.resume:
            validate()
        while steps < args.steps and not stopping:
            stop_at = min(args.steps, (steps // args.validate_every + 1) * args.validate_every)
            count = min(PPO["rollout_steps"], (stop_at - steps) // args.envs)
            observations = np.empty((count, args.envs, CLEARANCE_SIZE), np.float32)
            actions = np.empty((count, args.envs), np.int64)
            log_probs = np.empty((count, args.envs), np.float32)
            rewards, terminals, values = (np.empty_like(log_probs) for _ in range(3))
            episode_rows = []
            with torch.inference_mode():
                for index in range(count):
                    observations[index] = states
                    logits, value = model.policy_value(torch.as_tensor(states, device=device))
                    dist = Categorical(logits=logits)
                    action = dist.sample()
                    actions[index] = action.cpu().numpy()
                    log_probs[index] = dist.log_prob(action).cpu().numpy()
                    values[index] = value.cpu().numpy()
                    steps += args.envs
                    for agent, (env, move) in enumerate(zip(envs, actions[index])):
                        state, reward, done, _, info = env.step(move)
                        accumulated[agent] += reward
                        rewards[index, agent], terminals[index, agent] = reward, done
                        if done:
                            episode += 1
                            episode_rows.append({
                                **info, "episode": episode, "step": steps, "seed": env.arena.seed,
                                "reward": accumulated[agent], "epsilon": "",
                            })
                            accumulated[agent] = 0
                            state, _ = env.reset(seed=new_seed())
                        states[agent] = state
                _, final_value = model.policy_value(torch.as_tensor(states, device=device))
            adv, returns = gae(rewards, values, terminals, final_value.cpu().numpy(), PPO["gamma"], PPO["gae_lambda"])
            fraction = steps / args.steps
            lr = PPO["learning_rate"] + fraction * (PPO["learning_rate_end"] - PPO["learning_rate"])
            entropy_coefficient = PPO["entropy_initial"] + fraction * (PPO["entropy_final"] - PPO["entropy_initial"])
            optimizer.param_groups[0]["lr"] = lr
            data = (observations.reshape(-1, CLEARANCE_SIZE), actions.ravel(), log_probs.ravel(), adv.ravel(), returns.ravel())
            metrics = update(model, optimizer, data, sampler, device, entropy_coefficient)
            update_log.writerow({"step": steps, **metrics, "learning_rate": lr, "entropy_coefficient": entropy_coefficient})
            for row in episode_rows:
                log.writerow({**row, "loss": metrics["loss"]})
            if steps == stop_at or stopping:
                validate()
        print(f"{'Stopped with resume snapshot' if stopping else 'Training complete'}: {run}", flush=True)
    finally:
        log_file.close()
        val_file.close()
        update_file.close()
        for env in envs:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int, default=240_000)
    parser.add_argument("--envs", type=int, default=20)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validate-every", type=int, default=10_000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.envs <= 128 or args.steps <= 0 or args.validate_every <= 0:
        parser.error("Use positive interaction and validation counts and 1–128 arenas.")
    if args.steps % args.envs or args.validate_every % args.envs:
        parser.error("Interaction budgets and validation intervals must be multiples of --envs.")
    train(args)


if __name__ == "__main__":
    main()
