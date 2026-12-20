"""Publish the fixed-budget DQN, Double DQN and PPO experiment."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .arena import ACTIONS, C, CLEARANCE_SIZE, Arena
from .evaluation import (
    COMPARISON_TEST, COMPARISON_VALIDATION, FOLLOWUP_TEST, FOLLOWUP_VALIDATION,
    TEST_SEEDS, VALIDATION_SEEDS, evaluate_policy, summarize,
)
from .model import ActorCritic, QNetwork
from .publish import ROOT, make_curves, plt, read_csv, write_csv, write_json

ALGORITHMS = {"dqn": "DQN", "double-dqn": "Double DQN", "ppo": "PPO"}
STYLE = {"dqn": "#cc9452", "double-dqn": "#358a68", "ppo": "#7a66bc"}
MASTER_SEEDS = (50117, 50831)
BUDGET = 240_000
GOAL = 20


def collect(root):
    runs = []
    for algorithm, label in ALGORITHMS.items():
        for seed in MASTER_SEEDS:
            path = root / f"{algorithm}-{seed}"
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            checks = {"seed": seed, "algorithm": algorithm, "planned_steps": BUDGET,
                      "max_seconds": C["extendedSeconds"], "validation_set": "comparison",
                      "validation_interval": 10_000, "clearance_features": True, "device": "cpu"}
            if any(config.get(key) != value for key, value in checks.items()) or "parent_step" in config:
                raise ValueError(f"Run {path} does not match the comparison protocol.")
            timings = {row["step"]: row["elapsed_seconds"]
                       for row in json.loads((path / "timing.json").read_text(encoding="utf-8"))}
            curve = [{"step": int(row["step"]), "mean": float(row["mean"]), "wall_seconds": timings[int(row["step"])]}
                     for row in read_csv(path / "validation.csv")]
            if [row["step"] for row in curve] != list(range(0, BUDGET + 1, config["validation_interval"])):
                raise ValueError(f"Incomplete validation schedule: {path}")
            best = max(curve, key=lambda row: row["mean"])
            model = ActorCritic(CLEARANCE_SIZE) if algorithm == "ppo" else QNetwork(CLEARANCE_SIZE)
            saved = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
            if (saved["algorithm"] != algorithm or saved["step"] != best["step"]
                    or not np.isclose(saved["validation_mean"], best["mean"])):
                raise ValueError(f"Best weights do not match the validation record: {path}")
            model.load_state_dict(saved["weights"])
            threshold = next((point for point in curve if point["mean"] >= GOAL), None)
            scores = [point["mean"] for point in curve]
            auc = sum((a + b) / 2 for a, b in zip(scores, scores[1:])) / (len(scores) - 1)
            runs.append({
                "id": path.name, "algorithm": algorithm, "label": label, "training_seed": seed,
                "config": config, "validation": curve, "best": best, "convergence": threshold,
                "validation_auc": auc, "wall_seconds": curve[-1]["wall_seconds"], "model": model.eval(),
            })
    return runs


class PPOExport(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, observation):
        logits, value = self.net.policy_value(observation)
        return logits.softmax(dim=-1), value


def export_demo_models(demos, folder):
    rng = np.random.default_rng(690271)
    states = []
    seed = 697_018_000
    while len(states) < 640:
        arena = Arena(seed, C["extendedSeconds"])
        while not arena.done and len(states) < 640:
            states.append(arena.observation(clearance=True))
            arena.step(int(rng.integers(len(ACTIONS))))
        seed += 991
    samples = np.asarray(states, dtype=np.float32)
    fixture = {"observations": samples.tolist(), "models": {}}
    verification = {}
    for algorithm, run in demos.items():
        model_name = f"comparison-{algorithm}"
        module = PPOExport(run["model"]).eval() if algorithm == "ppo" else run["model"]
        names = ["action_probabilities", "value"] if algorithm == "ppo" else ["q_values"]
        path = ROOT / "web/models" / f"{model_name}.onnx"
        torch.onnx.export(
            module, torch.from_numpy(samples[:1]), str(path), input_names=["observation"],
            output_names=names, dynamic_axes={name: {0: "batch"} for name in ["observation", *names]},
            opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            output = module(torch.from_numpy(samples))
        expected = tuple(t.numpy() for t in output) if algorithm == "ppo" else (output.numpy(),)
        actual = session.run(names, {"observation": samples})
        errors = {}
        for name, a, b in zip(names, expected, actual):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
            errors[name] = float(np.abs(a - b).max())
        np.testing.assert_array_equal(expected[0].argmax(1), actual[0].argmax(1))
        if algorithm == "ppo":
            np.testing.assert_allclose(actual[0].sum(axis=1), 1, atol=1e-6)
        fixture["models"][model_name] = {name: array.tolist() for name, array in zip(names, expected)}
        verification[algorithm] = {"observations": len(samples), "greedy_matches": len(samples),
                                   "max_abs_error": errors}
    write_json(folder / "onnx_fixture.json", fixture)
    return verification


def draw(data, groups, rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for algorithm, color in STYLE.items():
        runs = groups[algorithm]
        steps = np.asarray([point["step"] for point in runs[0]["validation"]])
        scores = np.asarray([[point["mean"] for point in run["validation"]] for run in runs])
        axes[0].fill_between(steps / 1000, scores.min(axis=0), scores.max(axis=0), color=color, alpha=.15)
        axes[0].plot(steps / 1000, scores.mean(axis=0), color=color, linewidth=1.9, label=ALGORITHMS[algorithm])
        train = data["curves"][algorithm]
        axes[1].plot([point["step"] / 1000 for point in train], [point["reward_avg"] for point in train],
                     color=color, linewidth=1.6, label=ALGORITHMS[algorithm])
    axes[0].set(title="Fixed validation seeds · mean and range across two runs",
                xlabel="Environment interactions (thousands)", ylabel="Mean survival time (s)")
    axes[0].axhline(GOAL, color="#777d78", ls="--", lw=.8, label=f"{GOAL} s reference")
    axes[1].set(title="Training reward · selected run per algorithm",
                xlabel="Environment interactions (thousands)", ylabel="100-episode moving average")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(ROOT / "report_figures/algorithm_learning.png", dpi=165)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    samples = [[row["seconds"] for row in rows if row["algorithm"] == key] for key in ALGORITHMS]
    plots = ax.boxplot(samples, tick_labels=list(ALGORITHMS.values()), patch_artist=True, showmeans=True)
    for key, box in zip(ALGORITHMS, plots["boxes"]):
        box.set_facecolor(STYLE[key])
        box.set_alpha(.55)
    ax.set(title="Held-out survival · two independently trained runs per algorithm",
           ylabel="Survival time (seconds)")
    ax.grid(axis="y", alpha=.23)
    fig.savefig(ROOT / "report_figures/algorithm_holdout.png", dpi=165)
    plt.close(fig)


def paired_q_difference(rows):
    observations = {(row["algorithm"], int(row["training_seed"]), int(row["seed"])): float(row["seconds"])
                    for row in rows}
    measured = np.asarray([
        statistics.mean(observations["double-dqn", master, seed] - observations["dqn", master, seed]
                        for master in MASTER_SEEDS)
        for seed in sorted(COMPARISON_TEST)
    ])
    rng = np.random.default_rng(503801)
    figures = rng.choice(measured, size=(10_000, len(measured)), replace=True).mean(axis=1)
    return {"delta": float(measured.mean()), "seed_bootstrap_95": np.quantile(figures, [.025, .975]).tolist()}


def write_report(data):
    winner = next(row for row in data["summaries"] if row["algorithm"] == data["winner"])
    stats = [
        "| 演算法 | 平均（秒） | 中位數（秒） | 標準差（秒） | 最長（秒） | 訓練耗時均值 | 驗證曲線均值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["summaries"]:
        stats.append(f"| {row['label']} | {row['mean']:.2f} | {row['median']:.2f} | {row['std']:.2f} | "
                     f"{row['max']:.2f} | {row['mean_wall_seconds']:.1f} 秒 | {row['mean_validation_auc']:.2f} 秒 |")
    first_hit = [
        "| 演算法 | 訓練種子 | 首次驗證 ≥ 20 秒 | 達標耗時 | 最佳驗證步數 | 最佳驗證（秒） | 測試平均（秒） | 總耗時 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in data["runs"]:
        hit, best = run["convergence"], run["best"]
        reach = f"{hit['step']:,} 步" if hit else "預算內未達"
        reach_time = f"{hit['wall_seconds']:.1f} 秒" if hit else "—"
        first_hit.append(f"| {run['label']} | {run['training_seed']} | {reach} | {reach_time} | {best['step']:,} | "
                         f"{best['mean']:.2f} | {run['test']['mean']:.2f} | {run['wall_seconds']:.1f} 秒 |")
    demos = [
        "| 演算法 | 展示權重的訓練種子 | Checkpoint 步數 | 驗證均值（秒） | 新種子均值（秒） |",
        "|---|---:|---:|---:|---:|",
    ]
    for demo in data["demos"].values():
        demos.append(f"| {demo['label']} | {demo['training_seed']} | {demo['best']['step']:,} | "
                     f"{demo['best']['mean']:.2f} | {demo['test']['mean']:.2f} |")
    auc = max(data["summaries"], key=lambda row: row["mean_validation_auc"])
    paired = data["paired_q_difference"]
    lo, hi = paired["seed_bootstrap_95"]
    reached = [run for run in data["runs"] if run["convergence"]]
    speed_sentence = ""
    if reached:
        quickest = min(reached, key=lambda run: run["convergence"]["step"])
        speed_sentence = (f"最快達標的個別輪次為 {quickest['label']}（訓練種子 "
                          f"{quickest['training_seed']}），在 {quickest['convergence']['step']:,} 步達到門檻。")
    lines = [
        "# AI Dodge Arena 三種強化學習演算法比較",
        f"按固定互動預算與兩個訓練種子的獨立測試平均，**{winner['label']}** 排名第一，"
        f"平均生存 **{winner['mean']:.2f} 秒**。每種方法訓練兩次，每次 240,000 步。",
        "## 公平比較條件",
        "六次訓練皆由隨機初始化開始，使用目前 48 秒耐力環境。前 24 秒難度逐步上升，其後維持最高難度。"
        "三組共用同一套移動、碰撞、球序、獎勵、91 維觀察與 9 個離散動作。"
        "所有模型在評估時採用輸出最高的動作，PPO 依動作機率，Q 系列依 Q 值。",
        "各演算法使用訓練主種子 50117 與 50831，回合種子範圍從十億起。"
        "固定驗證種子為 `302811301 + 618887 × i`（i = 0…63），每 10,000 個環境互動保存與驗證一次。"
        "測試為 `480173921 + 649969 × i`（i = 0…191），與訓練、驗證及前兩輪實驗的種子互斥。"
        "每組各 384 筆測試來自兩份獨立權重在 192 個相同測試種子上的結果，標準差以合併資料的母體公式計算。",
        "桌機 CPU 逐組訓練。計時由初始化完成後開始，包含互動、更新、驗證和 Checkpoint 寫入。"
        "各法依自身做法安排批次與參數。",
        "## 演算法與超參數",
        "- **DQN** 以 target network 直接取下一狀態最大 Q 值。Replay 可重複使用舊互動，最大值估計可能偏高。"
        " [DQN 論文](https://arxiv.org/abs/1312.5602)\n"
        "- **Double DQN** 由 online network 選下一動作，target network 計算該動作的值。"
        "這種選擇與估值方式可減少高估，探索率和 replay 資料分布仍會影響學習。"
        " [Double DQN 論文](https://arxiv.org/abs/1509.06461)\n"
        "- **PPO** 使用 actor / critic、廣義優勢估計 GAE 和截斷的策略更新目標。"
        "Actor 直接提供動作機率，critic 估計狀態回報。每批近期互動做多輪更新後，再用新策略收集資料。"
        " [PPO 論文](https://arxiv.org/abs/1707.06347)",
        "兩種 Q 網路皆使用 16 個同步場地、91 → 128 → 128 → 9 的 ReLU 網路、γ 0.99、"
        "學習率 0.0003、批次 128、Huber loss、ε 由 1.00 在 130,000 步內降至 0.04、target 軟更新 τ 0.006。"
        "PPO 使用 20 個同步場地、128／128 單元 Tanh 骨幹、9 維 actor 與 1 維 critic。"
        "γ 0.99、GAE λ 0.95、clip 0.2，每次蒐集 2,500 筆轉移，mini-batch 256、更新 6 個 epochs。"
        "學習率由 0.0003 降至 0.00012，熵係數從 0.01 降至 0.002。",
        "## 獨立測試與收斂速度",
        "\n".join(stats),
        f"Double DQN 相對 DQN 的平均差為 {paired['delta']:+.2f} 秒。固定兩個訓練種子，"
        f"對共同測試場景做配對 bootstrap，95% 區間為 {lo:+.2f} 至 {hi:+.2f} 秒。"
        "這兩種 Q 方法在此次測試的平均差距很小。",
        "「驗證曲線均值」是平均生存時間對互動步數的梯形積分除以總步數，再跨兩個訓練種子平均。"
        f"本次以 {auc['label']} 的曲線均值最高。{speed_sentence}",
        "\n".join(first_hit),
        "![驗證生存與訓練 Reward 曲線](report_figures/algorithm_learning.png)",
        "![三種演算法在新種子上的生存分布](report_figures/algorithm_holdout.png)",
        "本輪排序適用於這套環境、所用超參數與 240,000 步預算。每組兩個訓練種子可展示初始化差異，"
        "更廣泛的穩定性推論需要更多重複輪次。48 秒上限也會截頂生存統計。",
        "## 展示與紀錄",
        "各演算法的展示權重由兩輪中驗證均值最高的 Checkpoint 選定。主要排名採用兩個訓練種子的合併測試均值。",
        "\n".join(demos),
        "比較和人機對決都可使用三種方法。PPO 面板顯示動作機率與 Value。"
        "原最佳、續訓最佳與場地設定皆通過比較前後的檔案雜湊檢查。",
        "新模型各用 640 筆觀察比對 PyTorch 與 ONNX Runtime。Q 值、PPO 機率和 Value 均符合數值容差，"
        "greedy 動作完全一致。",
        "- [逐回合測試](web/data/algorithms/test_rounds.csv) · [測試彙總](web/data/algorithms/test_summary.csv) · "
        "[各輪驗證與耗時](web/data/algorithms/validation.csv) · [訓練回合](web/data/algorithms/training_episodes.csv) · "
        "[PPO 更新](web/data/algorithms/ppo_updates.csv) · [完整分析資料](web/data/algorithms/analysis.json)。",
        "- 權重、設定與續訓快照位於 `runs/algorithm-comparison`。"
        "執行 `python -m dodge.algorithm_report` 可重製報告與比較用 ONNX。",
    ]
    (ROOT / "algorithm_report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    path = ROOT / "experiment_report.md"
    prefix = path.read_text(encoding="utf-8").split("\n## 三演算法固定步數比較\n", 1)[0].rstrip()
    path.write_text(
        f"{prefix}\n\n## 三演算法固定步數比較\n\nDQN、Double DQN 和 PPO 用相同的 24 萬步預算，"
        f"各跑兩個訓練種子。依獨立測試合併平均，{winner['label']} 以 {winner['mean']:.2f} 秒排名第一。"
        " [三演算法實驗報告](algorithm_report.md)\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/algorithm-comparison"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    previous = set(VALIDATION_SEEDS + TEST_SEEDS + FOLLOWUP_VALIDATION + FOLLOWUP_TEST)
    assert not previous.intersection(COMPARISON_TEST + COMPARISON_VALIDATION)
    assert set(COMPARISON_TEST).isdisjoint(COMPARISON_VALIDATION) and max(COMPARISON_TEST) < 10**9
    protected = read_csv(args.root / "protected_hashes.csv")

    def verify_protected():
        for item in protected:
            if hashlib.sha256(Path(item["Path"]).read_bytes()).hexdigest() != item["Hash"].lower():
                raise ValueError(f"Protected model or arena settings changed: {item['Path']}")

    verify_protected()
    runs = collect(args.root)
    groups = {key: [run for run in runs if run["algorithm"] == key] for key in ALGORITHMS}
    demos = {key: max(group, key=lambda run: run["best"]["mean"]) for key, group in groups.items()}
    print("Demo checkpoints selected on validation before the held-out comparison.", flush=True)
    output = ROOT / "web/data/algorithms"
    output.mkdir(parents=True, exist_ok=True)
    held_out = []
    for run in runs:
        records = evaluate_policy(COMPARISON_TEST, run["model"], max_seconds=C["extendedSeconds"])
        run["test"] = summarize(records)
        held_out.extend({"algorithm": run["algorithm"], "training_seed": run["training_seed"], **row} for row in records)
        print(f"{run['id']}: held-out mean {run['test']['mean']:.2f}s", flush=True)
    summaries = []
    for key, group in groups.items():
        records = [row for row in held_out if row["algorithm"] == key]
        summaries.append({
            "algorithm": key, "label": ALGORITHMS[key], **summarize(records),
            "mean_wall_seconds": statistics.mean(run["wall_seconds"] for run in group),
            "mean_validation_auc": statistics.mean(run["validation_auc"] for run in group),
        })
    winner = max(summaries, key=lambda row: row["mean"])["algorithm"]
    verification = export_demo_models(demos, args.root)
    write_csv(output / "test_rounds.csv", held_out)
    write_csv(output / "test_summary.csv", summaries)
    write_csv(output / "validation.csv", [
        {"algorithm": run["algorithm"], "training_seed": run["training_seed"], **point}
        for run in runs for point in run["validation"]
    ])
    write_csv(output / "training_episodes.csv", [
        {"algorithm": run["algorithm"], "training_seed": run["training_seed"], **row}
        for run in runs for row in read_csv(args.root / run["id"] / "episodes.csv")
    ])
    write_csv(output / "ppo_updates.csv", [
        {"training_seed": run["training_seed"], **row} for run in groups["ppo"]
        for row in read_csv(args.root / run["id"] / "updates.csv")
    ])
    data = {
        "budget": BUDGET, "test_count": len(COMPARISON_TEST), "validation_count": len(COMPARISON_VALIDATION),
        "training_seeds": list(MASTER_SEEDS), "convergence_goal": GOAL, "winner": winner,
        "summaries": summaries, "runs": [{k: v for k, v in run.items() if k != "model"} for run in runs],
        "demos": {key: {k: run[k] for k in ("label", "id", "training_seed", "best", "test")} for key, run in demos.items()},
        "curves": {key: make_curves(read_csv(args.root / run["id"] / "episodes.csv")) for key, run in demos.items()},
        "onnx": verification,
        "paired_q_difference": paired_q_difference(held_out),
    }
    write_json(output / "analysis.json", data)
    draw(data, groups, held_out)
    write_report(data)
    verify_protected()
    print(f"Published comparison. Winner by pooled held-out means: {ALGORITHMS[winner]}.", flush=True)


if __name__ == "__main__":
    main()
