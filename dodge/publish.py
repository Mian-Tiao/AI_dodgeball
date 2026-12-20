"""Evaluate held-out seeds, export ONNX checkpoints, and generate report assets."""

import argparse
import csv
import json
import shutil
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch

from .arena import ACTIONS, HEIGHT, OBS_SIZE, RADIUS, WIDTH, Arena
from .evaluation import TEST_SEEDS, THRESHOLD, VALIDATION_SEEDS, evaluate_policy, summarize
from .model import QNetwork

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "random": "隨機移動", "still": "原地不動", "untrained": "未訓練神經網路",
    "early": "訓練初期", "mid": "訓練中期", "best": "最佳模型",
}
CHECKPOINTS = ("untrained", "early", "mid", "best")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    encoding="utf-8")


def make_curves(episodes):
    keys = ("reward", "loss", "seconds")
    windows = {key: deque(maxlen=100) for key in keys}
    series = []
    for row in episodes:
        point = {"step": int(row["step"])}
        for key in keys:
            value = float(row[key]) if row[key] else None
            windows[key].append(value)
            recent = [x for x in windows[key] if x is not None]
            point[key] = value
            point[f"{key}_avg"] = sum(recent) / len(recent) if recent else None
        series.append(point)
    return series


def export_models(models, onnx_dir, data_dir, run):
    rng = np.random.default_rng(957107)
    observations = []
    for i in range(24):
        arena = Arena(945_001 + i * 947)
        while not arena.done and len(observations) < 720:
            observations.append(arena.observation())
            arena.step(int(rng.integers(len(ACTIONS))))
    samples = np.asarray(observations, dtype=np.float32)
    np.testing.assert_array_equal(np.clip(samples, -1, 1), samples)
    verification = {}
    expected_q = {}
    for key, network in models.items():
        target = onnx_dir / f"{key}.onnx"
        torch.onnx.export(
            network, torch.from_numpy(samples[:1]), str(target), input_names=["observation"],
            output_names=["q_values"], dynamic_axes={"observation": {0: "batch"}, "q_values": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(target))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            reference = network(torch.from_numpy(samples)).numpy()
        converted = session.run(["q_values"], {"observation": samples})[0]
        np.testing.assert_allclose(reference, converted, atol=1e-5, rtol=1e-5)
        expected_actions = reference.argmax(1)
        np.testing.assert_array_equal(expected_actions, converted.argmax(1))
        verification[key] = {
            "observations": len(samples), "max_abs_q_error": float(np.max(np.abs(reference - converted))),
            "greedy_matches": int(np.count_nonzero(expected_actions == converted.argmax(1))),
        }
        expected_q[key] = reference.tolist()
        print(f"ONNX {key}: {verification[key]}", flush=True)
    write_json(data_dir / "onnx_verification.json", verification)
    write_json(run / "onnx_fixture.json", {"observations": samples.tolist(), "q_values": expected_q})
    return verification


def make_figures(output, curves, validation, results):
    plt.rcParams.update({
        "figure.facecolor": "#f2f5ef", "axes.facecolor": "#fdfefd", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#94a79c",
        "grid.color": "#cbd8ce", "grid.alpha": 0.65,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    x = [row["step"] for row in curves]
    for ax, field, title in zip(axes.flat, ("reward", "loss", "seconds"),
                                ("Episode reward", "Episode loss", "Training survival (seconds)")):
        ax.plot(x, [row[field] if row[field] is not None else np.nan for row in curves],
                color="#7baa8a", alpha=.45, linewidth=.65, label="Episode")
        ax.plot(x, [row[f"{field}_avg"] if row[f"{field}_avg"] is not None else np.nan for row in curves],
                color="#156641", linewidth=1.9, label="100-episode moving average")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Environment transitions")
        ax.grid(axis="y")
        ax.legend(loc="best", fontsize=8)
    ax = axes.flat[3]
    ax.plot([r["step"] for r in validation], [r["mean"] for r in validation],
            color="#156641", linewidth=1.8, marker=".", label="Mean across validation seeds")
    ax.set_title("Validation survival (seconds)", loc="left")
    ax.set_xlabel("Environment transitions")
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    fig.savefig(output / "training.png", dpi=165)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.4, 4.1), layout="constrained")
    labels = ["Random", "Still", "Untrained", "Early", "Mid", "Best"]
    means = [row["mean"] for row in results]
    deviations = [row["std"] for row in results]
    bars = ax.bar(labels, means, yerr=deviations, capsize=4,
                  color=["#9eb4a7"] * 5 + ["#248152"], error_kw={"ecolor": "#34483b"})
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in means], padding=-17, color="#13291d")
    ax.set_ylim(0, max(m + s for m, s in zip(means, deviations)) * 1.11)
    ax.set_ylabel("Survival time (seconds)")
    ax.set_title(f"Held-out evaluation · {results[0]['n']} shared seeds · mean ± population SD", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(output / "evaluation.png", dpi=165)
    plt.close(fig)


def corner_policy(action):
    def move(arena):
        ax, ay = ACTIONS[action]
        x_target = RADIUS if ax < 0 else WIDTH - RADIUS
        y_target = RADIUS if ay < 0 else HEIGHT - RADIUS
        return 0 if (arena.x, arena.y) == (x_target, y_target) else action
    return move


def reward_audit():
    corners = [("左上", 5), ("右上", 6), ("左下", 7), ("右下", 8)]
    audits = []
    for label, action in corners:
        rows = evaluate_policy(TEST_SEEDS, corner_policy(action))
        audits.append({
            "label": label, "mean_reward": float(np.mean([r["reward"] for r in rows])),
            **summarize(rows),
        })
    return audits


def paired_ci(best_rows, random_rows):
    diff = np.asarray([b["seconds"] - r["seconds"] for b, r in zip(best_rows, random_rows)])
    rng = np.random.default_rng(78521)
    samples = rng.choice(diff, (6000, len(diff)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def report(results, training, validation, audit, verification, best_rows, ci, episodes, run, comparison):
    best, random = results[-1], results[0]
    boost = (best["mean"] / random["mean"] - 1) * 100
    val_best = next(row for row in validation if row["step"] == best["step"])
    table = [
        "| 策略 | 互動步數 | 平均（秒） | 中位數（秒） | 最長（秒） | 標準差（秒） | ≥ 12 秒 | 24 秒通關 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        step = "—" if r["step"] is None else f"{r['step']:,}"
        table.append(f"| {r['label']} | {step} | {r['mean']:.2f} | {r['median']:.2f} | "
                     f"{r['max']:.2f} | {r['std']:.2f} | {r['threshold_rate']:.2%} | {r['clear_rate']:.2%} |")
    corner_table = [
        "| 策略 | 平均生存（秒） | 平均 Reward | 實際移動步占比 | 邊界帶步占比 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in [*audit, best]:
        corner_table.append(f"| {r['label']} | {r['mean']:.2f} | {r['mean_reward']:.2f} | "
                            f"{r['move_rate']:.1%} | {r['edge_rate']:.1%} |")
    failures = sorted((row for row in best_rows if row["hit"]), key=lambda row: row["seconds"])[:3]
    fail_lines = [
        f"- 種子 `{r['seed']}` 於 {r['seconds']:.2f} 秒出局，角色位置為 "
        f"({r['end_x']:.1f}, {r['end_y']:.1f})，當時場上有 {r['balls']} 顆球。"
        for r in failures
    ]
    onnx_lines = [
        f"| {LABELS[key]} | {v['observations']} | {v['max_abs_q_error']:.3g} | {v['greedy_matches']}/{v['observations']} |"
        for key, v in verification.items()
    ]
    method_runs = ""
    if comparison:
        method_runs = "\n\n以相同超參數各跑一輪，再按各輪最高的驗證平均生存時間選定展示與測試來源。\n"
        for entry in comparison:
            method_runs += (f"\n- {entry['device_name']} 的最佳驗證結果為 {entry['mean']:.2f} 秒"
                            f"（{entry['step']:,} 步）。")
    lines = [
        "# AI Dodge Arena 實驗報告",
        f"最佳模型在 {best['n']} 個未參與訓練與模型選擇的種子中，平均存活 **{best['mean']:.2f} 秒**。"
        f"隨機策略為 **{random['mean']:.2f} 秒**，增幅 **{boost:.1f}%**。"
        f"同種子平均差為 {best['mean'] - random['mean']:.2f} 秒，配對 bootstrap 的 95% 區間為 "
        f"{ci[0]:.2f} 至 {ci[1]:.2f} 秒（6,000 次重抽樣）。",
        "## 設計與選模",
        f"選定的訓練使用 {training['device_name']}、PyTorch {training['pytorch']}、"
        f"{training['rollouts']} 個環境與訓練主種子 {training['seed']}。累計 {training['actual_steps']:,} 步、"
        f"{episodes:,} 個完整回合。訓練種子由主種子產生，範圍為 10 億至 2³²−1。"
        f"每約 10,000 步以 {len(VALIDATION_SEEDS)} 個固定種子驗證。最佳模型為 "
        f"{best['step']:,} 步的權重，驗證均值 {val_best['mean']:.2f} 秒。"
        "獨立測試種子與訓練、驗證種子互斥，各策略同種子各跑一次。"
        "隨機策略每步均勻採樣 9 個動作，四個神經網路均用 argmax 且關閉探索。"
        + method_runs,
        "## 共用測試條件的結果",
        "\n".join(table),
        "標準差使用母體公式，通關上限為 24 秒。未訓練網路可能因初始輸出偏好持續往同一方向移動，"
        "因此另保留均勻隨機與完全靜止基準。較晚的權重可能退步，最佳模型依獨立驗證集選出。",
        "![各策略的獨立測試平均及標準差](report_figures/evaluation.png)",
        "## 訓練曲線",
        "![每回合 Reward、Loss、生存時間及驗證曲線](report_figures/training.png)",
        "Episode Loss 為該回合期間發生的全域 replay mini-batch Huber loss 平均。"
        "暖身期間沒有參數更新，對應的表格值為空。曲線的移動平均使用最近 100 個完成回合。",
        "## 獎勵稽核",
        "以四個基準策略從中心斜走到合法活動範圍的角落，到達後改為停止。這些對照使用同一批測試種子。"
        "下表的移動指角色座標實際改變，抵住牆壁的動作算靜止。邊界帶由可活動範圍往內 47 像素。",
        "\n".join(corner_table),
        f"最佳模型每回合平均最長連續靜止段為 {best['idle_mean']:.2f} 秒。"
        "受測角落序列的平均 Reward 與生存時間均可直接和模型比較。"
        "邊帶扣分最多每步 0.03，低於存活獎勵 0.06。命中立即停止計分，且只在完整存活時發放通關獎勵。",
        "## 失敗案例與限制",
        "\n".join(fail_lines) or "此批測試皆通關。",
        "固定只觀察最近六顆球，場上多於六顆時可能漏掉較遠但高速接近的球。"
        "訓練和測試共用同一種生成分布，這項實驗只驗證種子泛化。"
        "生存時間在 24 秒截頂，較高的通關率會使兩個強策略的差距縮小。",
        "## 模型匯出驗證",
        "以實際模擬狀態逐一比較 PyTorch CPU 與 ONNX Runtime CPU 的九個 Q 值，"
        "並檢查 argmax 完全一致。各模型也保留同一批輸入供瀏覽器 WebAssembly 驗收。",
        "\n".join([
            "| Checkpoint | 觀察數 | 最大 Q 值絕對誤差 | Greedy 動作一致 |",
            "|---|---:|---:|---:|", *onnx_lines,
        ]),
        "## 資料與重現",
        "- [獨立測試逐回合](web/data/test_rounds.csv) · [訓練回合](web/data/training_episodes.csv) · "
        "[驗證紀錄](web/data/validation.csv) · [角落稽核](web/data/reward_audit.json)。",
        f"- 訓練權重與續訓快照位於 `{run.as_posix()}`。重新產生資料請執行 "
        f"`python -m dodge.publish --run {run.as_posix()}`。",
    ]
    (ROOT / "experiment_report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--other-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert set(VALIDATION_SEEDS).isdisjoint(TEST_SEEDS)
    run = args.run
    training = json.loads((run / "config.json").read_text())
    data_dir, onnx_dir, figures = ROOT / "web/data", ROOT / "web/models", ROOT / "report_figures"
    for directory in (data_dir, onnx_dir, figures):
        directory.mkdir(parents=True, exist_ok=True)
    episodes = read_csv(run / "episodes.csv")
    validation = [{key: float(value) if key != "step" else int(value) for key, value in row.items()}
                  for row in read_csv(run / "validation.csv")]
    training["actual_steps"] = validation[-1]["step"]
    curves = make_curves(episodes)
    comparison = []
    if args.other_run:
        for candidate in [run, *args.other_run]:
            config = json.loads((candidate / "config.json").read_text())
            top = max(read_csv(candidate / "validation.csv"), key=lambda r: float(r["mean"]))
            comparison.append({"device_name": config["device_name"], "mean": float(top["mean"]),
                               "step": int(top["step"])})
        if comparison[0]["mean"] < max(row["mean"] for row in comparison):
            raise SystemExit("The published run must be selected by maximum validation mean.")

    models, steps = {}, {}
    for key in CHECKPOINTS:
        checkpoint = torch.load(run / f"{key}.pt", map_location="cpu", weights_only=True)
        models[key] = QNetwork().eval()
        models[key].load_state_dict(checkpoint["weights"])
        steps[key] = checkpoint["step"]
    results, all_rows = [], {}
    for key, label in LABELS.items():
        rows = evaluate_policy(TEST_SEEDS, models.get(key, key))
        all_rows[key] = rows
        stat = summarize(rows)
        results.append({"id": key, "label": label, "step": steps.get(key),
                        "mean_reward": float(np.mean([r["reward"] for r in rows])), **stat})
        print(f"Test {key}: {stat['mean']:.2f}s, max {stat['max']:.2f}s, 12s+ {stat['threshold_rate']:.1%}", flush=True)
    audit = reward_audit()
    ci = paired_ci(all_rows["best"], all_rows["random"])
    write_csv(data_dir / "test_rounds.csv", [
        {"strategy": key, "step": steps.get(key), **row}
        for key, rows in all_rows.items() for row in rows
    ])
    write_csv(data_dir / "test_summary.csv", results)
    shutil.copyfile(run / "episodes.csv", data_dir / "training_episodes.csv")
    shutil.copyfile(run / "validation.csv", data_dir / "validation.csv")
    write_json(data_dir / "reward_audit.json", audit)
    write_json(data_dir / "analysis.json", {
        "results": results, "training": training, "threshold": THRESHOLD, "test_count": len(TEST_SEEDS),
        "validation_count": len(VALIDATION_SEEDS), "validation": validation, "curves": curves,
        "paired_random_ci": ci, "runs": comparison,
    })
    verification = export_models(models, onnx_dir, data_dir, run)
    make_figures(figures, curves, validation, results)
    report(results, training, validation, audit, verification, all_rows["best"], ci, len(episodes), run, comparison)
    print("Published models, test records, training curves and experiment_report.md", flush=True)


if __name__ == "__main__":
    main()
