"""Select a continuation on fixed validation seeds and publish its held-out evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .arena import ACTIONS, C, OBS_SIZE, Arena
from .evaluation import FOLLOWUP_TEST, FOLLOWUP_VALIDATION, TEST_SEEDS, VALIDATION_SEEDS, evaluate_policy, summarize
from .model import QNetwork
from .publish import ROOT, make_curves, paired_ci, plt, read_csv, write_csv, write_json

LABELS = {
    "half-decay": "半學習率／探索衰減",
    "quarter-decay": "四分之一學習率／探索衰減",
    "half-fixed": "半學習率／固定探索",
    "quarter-fixed": "四分之一學習率／固定探索",
    "clearance-1": "球路淨距／單步目標",
    "clearance-5": "球路淨距／五步目標",
    "endurance-smooth": "耐力續訓／平滑目標網路",
    "endurance-long-discount": "耐力續訓／平滑目標與長折扣",
}
COLORS = ("#86b8f5", "#d8b6f1", "#fcb27e", "#8fbab5", "#81cf86", "#f3d171", "#65d9c8", "#dc9cbd")
PROTOCOLS = (C["maxSeconds"], C["extendedSeconds"])


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    size = checkpoint["weights"]["layers.0.weight"].shape[1]
    model = QNetwork(size).eval()
    model.load_state_dict(checkpoint["weights"])
    return model, checkpoint


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_runs(root, run_names):
    candidates = []
    for index, name in enumerate(run_names):
        directory = root / name
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        validation = [{"step": int(row["step"]), "mean": float(row["mean"])}
                      for row in read_csv(directory / "validation.csv")]
        best = max(validation, key=lambda row: row["mean"])
        model, checkpoint = load_model(directory / "best.pt")
        if checkpoint["step"] != best["step"] or not np.isclose(checkpoint["validation_mean"], best["mean"]):
            raise ValueError(f"Run {name} checkpoint does not match its validation record.")
        if validation[-1]["step"] != config["planned_steps"]:
            raise ValueError(f"Run {name} has not finished.")
        if checksum(Path(config["parent_path"])) != config["parent_sha256"]:
            raise ValueError(f"Run {name} parent checkpoint differs from the recorded hash.")
        candidates.append({
            "id": name, "label": LABELS[name], "color": COLORS[index % len(COLORS)], "config": config,
            "validation": validation, "validation_mean": best["mean"], "step": best["step"],
            "total_step": checkpoint["total_step"], "observation_size": model.observation_size,
            "weight_sha256": checksum(directory / "best.pt"),
        })
    return candidates


def performance(rows):
    summary = summarize(rows)
    seconds = np.asarray([row["seconds"] for row in rows])
    return {
        **summary, "p10": float(np.quantile(seconds, .10)),
        "rate_25": float((seconds >= 25).mean()), "rate_30": float((seconds >= 30).mean()),
    }


def verify_export(model, folder, destination):
    path = destination / "optimized.onnx"
    rng = np.random.default_rng(860617)
    samples = []
    for seed in range(566_000_000, 566_000_050):
        arena = Arena(seed, C["extendedSeconds"])
        while not arena.done and len(samples) < 768:
            samples.append(arena.observation(model.observation_size > OBS_SIZE))
            arena.step(int(rng.integers(len(ACTIONS))))
        if len(samples) == 768:
            break
    samples = np.asarray(samples, np.float32)
    if len(samples) != 768:
        raise ValueError("Expected 768 parity observations.")
    torch.onnx.export(
        model, torch.from_numpy(samples[:1]), str(path), input_names=["observation"],
        output_names=["q_values"], dynamic_axes={"observation": {0: "batch"}, "q_values": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(samples)).numpy()
    actual = session.run(["q_values"], {"observation": samples})[0]
    np.testing.assert_allclose(expected, actual, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(expected.argmax(1), actual.argmax(1))
    details = {"observations": len(samples), "greedy_matches": len(samples),
               "max_abs_q_error": float(np.abs(expected - actual).max()), "sha256": checksum(path)}
    write_json(folder / "onnx_fixture.json", {"observations": samples.tolist(), "q_values": {"optimized": expected.tolist()}})
    return details


def draw_results(folder, candidates, winner, test):
    fig, ax = plt.subplots(figsize=(11.2, 5.5), layout="constrained")
    for run in candidates:
        history = run["validation"]
        ax.plot([row["step"] / 1000 for row in history], [row["mean"] for row in history],
                label=run["id"], linewidth=2.6 if run["id"] == winner["id"] else 1.25)
    for goal in (25, 30):
        ax.axhline(goal, color="#737b73", linestyle="--", linewidth=.9)
        ax.text(.995, goal + .25, f"{goal} s goal", transform=ax.get_yaxis_transform(), ha="right", fontsize=8)
    ax.set(xlabel="Additional training interactions within each run (thousands)",
           ylabel="Mean survival time (seconds)", title="48-second protocol · 96 fixed validation seeds")
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=8, ncols=2)
    fig.savefig(folder / "optimization_validation.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), layout="constrained", sharey=True)
    for ax, limit in zip(axes, PROTOCOLS):
        original, optimized = [next(row for row in test if row["id"] == key and row["limit"] == limit)
                               for key in ("original-best", winner["id"])]
        means = [original["mean"], optimized["mean"]]
        bars = ax.bar(["Original best", "Fine-tuned"], means, color=["#94aea0", "#20784c"])
        ax.bar_label(bars, fmt="%.2f s", padding=4)
        ax.set_title(f"{limit}-second protocol")
        ax.set_ylim(0, max(row["mean"] for row in test) * 1.24)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean survival time (seconds)")
    fig.suptitle(f"Held-out evaluation · {len(FOLLOWUP_TEST)} matched seeds")
    fig.savefig(folder / "optimization_holdout.png", dpi=165)
    plt.close(fig)


def write_report(results):
    winner = results["winner"]
    extended = C["extendedSeconds"]
    initial = results["initial_validation"]
    tests = results["test_results"]
    old = {row["limit"]: row for row in tests if row["id"] == "original-best"}
    new = {row["limit"]: row for row in tests if row["id"] == winner["id"]}
    standard = C["maxSeconds"]
    lower, upper = results["paired_ci"][str(extended)]
    peak = winner["validation_mean"]
    mean = new[extended]["mean"]
    goal = f"48 秒耐力模式的測試均值{'達到' if mean >= 25 else '仍低於'} 25 秒，"
    goal += f"{'已達到' if mean >= 30 else '仍低於'} 30 秒。"
    parameters = [
        "| 實驗 | 初始累計步數 | 學習率 | ε 初值 → 最低值 | γ | TD 步數 | Target τ | 最佳新增步數 | 驗證平均（秒） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["runs"]:
        c = row["config"]
        parameters.append(
            f"| {row['label']} | {c['parent_step']:,} | {c['learning_rate']:.7g} | "
            f"{c['epsilon_initial']:g} → {c['epsilon_final']:g} | {c['gamma']:g} | "
            f"{c.get('n_step', 1)} | {c.get('target_tau', 0):g} | {row['step']:,} | {row['validation_mean']:.2f} |"
        )
    test_table = [
        "| 策略 | 24 秒平均 | 48 秒平均 | 48 秒中位數 | 48 秒標準差 | 48 秒 P10 | ≥ 25 秒 | ≥ 30 秒 | 48 秒通關 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in (item for item in tests if item["limit"] == extended):
        short = next(item for item in tests if item["id"] == row["id"] and item["limit"] == standard)
        test_table.append(
            f"| {row['label']} | {short['mean']:.2f} | {row['mean']:.2f} | {row['median']:.2f} | "
            f"{row['std']:.2f} | {row['p10']:.2f} | {row['rate_25']:.2%} | "
            f"{row['rate_30']:.2%} | {row['clear_rate']:.2%} |"
        )
    c = winner["config"]
    original_24 = results["original_validation_24"]
    verification = results["onnx"]
    sections = [
        "# AI Dodge Arena 模型續訓實驗",
        f"從原本 180,000 步的最佳權重出發。新模型由 96 個固定驗證種子選出，"
        f"耐力模式的最高驗證均值從 **{initial:.2f} 秒**提升到 **{peak:.2f} 秒**。"
        f"在另外 {results['test_count']} 個首次使用的測試種子上，原最佳平均 "
        f"**{old[extended]['mean']:.2f} 秒**、續訓最佳平均 **{mean:.2f} 秒**。{goal}",
        "## 評估條件",
        "標準回合的上限維持 24 秒。同一種子的耐力回合把終止上限延至 48 秒，前 24 秒使用相同的"
        "球體、角色移動、碰撞與計分，接著維持最高發球頻率及球速範圍。"
        "每個安全步的獎勵、命中懲罰和每秒 100 分的計分一致。通關獎勵於各模式的回合上限發放。",
        "訓練種子範圍從 10 億起。續訓驗證種子為 `2103719 + 104729 × i`（i = 0…95），"
        "最終測試種子為 `78501731 + ((15485863 × i) mod 150000000)`（i = 0…255）。"
        "兩組與原始實驗種子互斥。所有策略在各模式使用同一批種子與 greedy 推論。"
        "每新增 10,000 步驗證並存檔，先固定全體候選與勝出模型，再跑最終測試。",
        "## 訓練比較",
        "18 萬步的檔案保存網路權重。各組以權重初始化 online 與 target 網路，建立新的 Adam 狀態、"
        "Experience Replay、回合與亂數流。耐力續訓的兩組再從已達 25 秒驗證目標的中間候選出發，"
        "比較平滑更新 target network（τ = 0.006）及更長折扣期。各組保留獨立快照和逐步驗證紀錄。",
        "\n".join(parameters),
        f"選出的組別為 **{winner['label']}**，該組新增 {winner['step']:,} 步，沿權重來源累計 "
        f"{winner['total_step']:,} 步。模型輸入為 {winner['observation_size']} 維，ε 從 "
        f"{c['epsilon_initial']:g} 變為 {c['epsilon_final']:g}。原始訓練末期的 ε 固定在 0.06，"
        "本輪用固定 0.06 與衰減方案比較，所有方案維持大於 0 的探索率。",
        "球路淨距特徵對每個動作估計未來 0.15、0.35 與 0.65 秒內可見球的最小表面距離，共 27 維。"
        "以球當前速度、候選方向與場地邊界估計相對線段，不讀取後續生成的球。新增輸入欄位的初始權重為零。"
        "動作由 Double DQN 的九個 Q 值決定。五步組把未來五步的實際折扣獎勵用作 TD 目標。",
        "![各組訓練期間的固定驗證曲線](report_figures/optimization_validation.png)",
        "## 最終獨立測試",
        "\n".join(test_table),
        f"同一種子的耐力平均差為 {mean - old[extended]['mean']:+.2f} 秒，"
        f"配對 bootstrap 95% 區間為 {lower:+.2f} 至 {upper:+.2f} 秒。"
        f"24 秒原規則下，{results['test_count']} 個新種子的平均從 {old[standard]['mean']:.2f} 秒"
        f"變成 {new[standard]['mean']:.2f} 秒。原有 48 個驗證種子上，原最佳為 "
        f"{original_24['original-best']:.2f} 秒，續訓最佳為 {original_24['optimized']:.2f} 秒。",
        f"耐力模式中，續訓最佳平均有 {new[extended]['edge_rate']:.1%} 的回合步數位於邊界帶，"
        f"實際移動步數占 {new[extended]['move_rate']:.1%}。測試涵蓋陌生發球序列，"
        "仍屬同一套球速、密度與場地分布。48 秒通關會截頂生存統計。",
        "![標準回合和耐力回合在新種子上的平均生存](report_figures/optimization_holdout.png)",
        "## 匯出與資料",
        f"原本的 `best.pt` 和 `web/models/best.onnx` 皆通過檔案雜湊比對。續訓模型獨立匯出到 "
        f"`web/models/optimized.onnx`。PyTorch 與 ONNX Runtime CPU 在 "
        f"{verification['observations']} 個真實模擬輸入上的 argmax 完全一致，"
        f"Q 值最大絕對誤差為 {verification['max_abs_q_error']:.3g}。",
        "- [各組參數與完整曲線](web/data/optimization/analysis.json) · "
        "[逐回合測試](web/data/optimization/test_rounds.csv) · [測試彙總](web/data/optimization/test_summary.csv) · "
        "[各組驗證](web/data/optimization/validation.csv) · [各組訓練回合](web/data/optimization/training_episodes.csv)。",
    ]
    (ROOT / "optimization_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    summary = (
        "## 模型續訓實驗\n\n"
        f"以 18 萬步的權重為起點，保留本報告的原始 24 秒實驗，另加入 48 秒耐力評估。"
        f"在 {results['test_count']} 個新的測試種子，耐力平均由 {old[extended]['mean']:.2f} 秒"
        f"提升至 {mean:.2f} 秒。{goal} [續訓實驗報告與新圖表](optimization_report.md)\n"
    )
    original_report = ROOT / "experiment_report.md"
    original = original_report.read_text(encoding="utf-8").split("\n## 模型續訓實驗\n", 1)[0].rstrip()
    original_report.write_text(f"{original}\n\n{summary}", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/optimization"))
    parser.add_argument("--runs", nargs="+", choices=LABELS, default=list(LABELS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for previous in (FOLLOWUP_VALIDATION, VALIDATION_SEEDS, TEST_SEEDS):
        assert set(FOLLOWUP_TEST).isdisjoint(previous)
    assert set(FOLLOWUP_VALIDATION).isdisjoint(VALIDATION_SEEDS + TEST_SEEDS)
    assert len(set(FOLLOWUP_TEST)) == len(FOLLOWUP_TEST) and max(FOLLOWUP_TEST + FOLLOWUP_VALIDATION) < 10**9
    original_files = [Path("runs/main/best.pt"), ROOT / "web/models/best.onnx"]
    source = read_csv(args.root / "source_hashes.csv")
    expected = [row["Hash"].lower() for row in source]
    assert [checksum(path) for path in original_files] == expected
    runs = inspect_runs(args.root, args.runs)
    winner = max(runs, key=lambda row: row["validation_mean"])
    print(f"Validation selected {winner['id']} at +{winner['step']:,}: {winner['validation_mean']:.2f}s", flush=True)
    output = ROOT / "web/data/optimization"
    output.mkdir(parents=True, exist_ok=True)

    populations, summaries = {}, []
    models = {
        "original-best": ("原最佳模型", load_model(original_files[0])[0]),
        "original-mid": ("原訓練中期", load_model(Path("runs/main/mid.pt"))[0]),
        **{run["id"]: (run["label"], load_model(args.root / run["id"] / "best.pt")[0]) for run in runs},
    }
    for key, (label, model) in models.items():
        for limit in PROTOCOLS:
            rounds = evaluate_policy(FOLLOWUP_TEST, model, max_seconds=limit)
            populations[key, limit] = rounds
            row = {"id": key, "label": label, "limit": limit, **performance(rounds)}
            summaries.append(row)
            print(f"Held out {key}, {limit}s: {row['mean']:.2f}s", flush=True)
    write_csv(output / "test_rounds.csv", [
        {"strategy": key, "limit": limit, **row}
        for (key, limit), rounds in populations.items() for row in rounds
    ])
    write_csv(output / "test_summary.csv", summaries)
    for filename in ("episodes.csv", "validation.csv"):
        export = "training_episodes.csv" if filename == "episodes.csv" else filename
        write_csv(output / export, [
            {"run": run["id"], **row} for run in runs for row in read_csv(args.root / run["id"] / filename)
        ])
    optimized = models[winner["id"]][1]
    verification = verify_export(optimized, args.root, ROOT / "web/models")
    result = {
        "runs": runs, "winner": winner, "test_count": len(FOLLOWUP_TEST), "validation_count": len(FOLLOWUP_VALIDATION),
        "initial_validation": runs[0]["validation"][0]["mean"],
        "curves": make_curves(read_csv(args.root / winner["id"] / "episodes.csv")),
        "test_results": summaries, "paired_ci": {
            str(limit): paired_ci(populations[winner["id"], limit], populations["original-best", limit])
            for limit in PROTOCOLS
        }, "onnx": verification, "original_validation_24": {
            name: performance(evaluate_policy(VALIDATION_SEEDS, model))["mean"]
            for name, model in (("original-best", models["original-best"][1]), ("optimized", optimized))
        },
    }
    write_json(output / "analysis.json", result)
    assert [checksum(path) for path in original_files] == expected
    draw_results(ROOT / "report_figures", runs, winner, summaries)
    write_report(result)
    print("Published continuation, ONNX verification, reports and genuine test data.", flush=True)


if __name__ == "__main__":
    main()
