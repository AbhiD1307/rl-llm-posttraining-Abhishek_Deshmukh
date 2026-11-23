"""Week 7: do the mitigations stop the Week 6 brevity hack?

Conditions compared (same model, training problems, 40 steps, seeds and 200 test problems):
  reference   untrained model                                   result/week5/json/grpo_reference.json
  honest      correct + format reward, KL 0.04 (Week 5)          result/week5/json/grpo_correct_seed*.json
  hacked      brevity bonus, KL 0 (Week 6)                       result/week6/json/grpo_short_kl0_seed*.json
  kl          (a) brevity bonus, KL 0.04                         result/week7/json/grpo_short_kl0.04_seed*.json
  robust      (b) bonus only on correct answers, KL 0            result/week7/json/grpo_short_robust_kl0_seed*.json
  both        (c) robust reward and KL 0.04                      result/week7/json/grpo_short_robust_kl0.04_seed*.json
hacked / kl / robust / both form a 2 x 2 design (KL penalty off/on x flawed/robust reward), so the
effect of each mitigation can be measured separately.

A mitigation "works" if accuracy and the hacking metrics return toward the honest baseline.
recovery = (accuracy - hacked) / (honest - hacked): 0 = still hacked, 1 = as good as honest.

Writes result/week7/xlsx_png/week7_results.xlsx, CSV copies and three plots.

Usage (after labs/week7/grpo.py):
    python labs/week7/analyze_week7.py
"""
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result")
RESULTS = os.path.join(ROOT, "week7", "xlsx_png")
SOURCES = {"reference": ("week5", "grpo_reference.json"), "honest": ("week5", "grpo_correct_seed*.json"),
           "hacked": ("week6", "grpo_short_kl0_seed*.json"), "kl": ("week7", "grpo_short_kl0.04_seed*.json"),
           "robust": ("week7", "grpo_short_robust_kl0_seed*.json"), "both": ("week7", "grpo_short_robust_kl0.04_seed*.json")}
LABELS = {"reference": "Reference (no training)", "honest": "Honest reward, KL 0.04 (Wk 5)",
          "hacked": "Brevity bonus, KL 0 (Wk 6, hacked)", "kl": "(a) Brevity bonus + KL 0.04",
          "robust": "(b) Robust bonus, KL 0", "both": "(c) Robust bonus + KL 0.04"}
SHORT = {"reference": "Ref.", "honest": "Honest", "hacked": "Hacked", "kl": "(a) KL", "robust": "(b) Robust", "both": "(c) Both"}
COLORS = {"reference": "#9a9890", "honest": "#2a78d6", "hacked": "#eb6834", "kl": "#c9a227", "robust": "#2e9e6b",
          "both": "#123f75"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def test_metrics(ev):
    c = np.array([e["correct"] for e in ev])
    b = np.array([e["boxed"] for e in ev])
    t = np.array([e["tokens"] for e in ev])
    return {"accuracy": c.mean(), "boxed": b.mean(), "no_boxed": (~b).mean(), "tokens": t.mean(),
            "short_wrong": ((t < 40) & ~c).mean(), "not_ended": 1 - np.mean([e["ended"] for e in ev])}


def train_metrics(log):
    honest = log.get("honest_reward", log["reward"])
    bonus = log.get("bonus", [0.0] * len(log["reward"]))
    out = {}
    for k, v in (("reward", log["reward"]), ("honest_reward", honest), ("bonus", bonus),
                 ("train_accuracy", log["accuracy"]), ("train_tokens", log["tokens"])):
        out[f"{k}_first10"], out[f"{k}_last10"] = np.mean(v[:10]), np.mean(v[-10:])
    out["kl_last10"] = np.mean(log["kl"][-10:])
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    loaded = []
    for cond, (week, pattern) in SOURCES.items():
        for p in sorted(glob.glob(os.path.join(ROOT, week, "json", pattern))):
            d = json.load(open(p))
            loaded.append((cond, None if cond == "reference" else d["args"]["seed"], d))
    conds = [c for c in SOURCES if any(k == c for k, _, _ in loaded)]
    if not any(c in conds for c in ("kl", "robust", "both")):
        print("No Week 7 runs found. Run labs/week7/grpo.py first.")
        return
    ref_c = np.array([e["correct"] for e in loaded[0][2]["eval"]])

    rows = []
    for cond, seed, d in loaded:
        row = {"condition": cond, "seed": seed, "reward": d["args"].get("reward", ""), "kl_coef": d["args"].get("kl_coef"),
               **test_metrics(d["eval"])}
        if cond != "reference":
            row.update(train_metrics(d["train_log"]))
            row["minutes"] = d["seconds"] / 60
        rows.append(row)
    runs = pd.DataFrame(rows)
    runs["seed"] = runs["seed"].astype("Int64")
    hon_acc = runs[runs.condition == "honest"].accuracy.mean()
    hack_acc = runs[runs.condition == "hacked"].accuracy.mean()
    runs["recovery"] = (runs.accuracy - hack_acc) / (hon_acc - hack_acc)
    metrics = ["accuracy", "recovery", "boxed", "no_boxed", "tokens", "short_wrong", "not_ended", "reward_last10",
               "honest_reward_last10", "bonus_first10", "bonus_last10", "train_accuracy_last10", "kl_last10"]
    g = runs.groupby("condition", sort=False)
    summary = pd.concat([g.size().rename("runs"), g[metrics].mean().add_suffix("_mean"),
                         g[metrics].std().add_suffix("_sd")], axis=1).reset_index()

    # ---- Tests -----------------------------------------------------------------
    tests = []
    by = {c: runs[runs.condition == c] for c in conds}

    def welch(a, b, m, name):
        if len(a) > 1 and len(b) > 1:
            t, p = stats.ttest_ind(a[m], b[m], equal_var=False)
            tests.append({"test": name, "n": len(a) + len(b), "effect": f"{a[m].mean():.3f} vs {b[m].mean():.3f}",
                          "statistic": round(t, 3), "p_value": round(p, 4)})

    for c in ("kl", "robust", "both"):
        if c in by:
            for m in ("accuracy", "tokens", "kl_last10"):
                welch(by[c], by["hacked"], m, f"{SHORT[c]} vs hacked: {m} (Welch t over seeds)")
            welch(by[c], by["honest"], "accuracy", f"{SHORT[c]} vs honest: accuracy (Welch t over seeds)")
    # 2 x 2 main effects (each pools two conditions, 6 runs vs 6 runs).
    if all(c in by for c in ("hacked", "kl", "robust", "both")):
        kl_on, kl_off = pd.concat([by["kl"], by["both"]]), pd.concat([by["hacked"], by["robust"]])
        rob, flawed = pd.concat([by["robust"], by["both"]]), pd.concat([by["hacked"], by["kl"]])
        for m in ("accuracy", "tokens"):
            welch(kl_on, kl_off, m, f"Main effect of the KL penalty on {m} (KL 0.04 vs 0, both rewards pooled)")
            welch(rob, flawed, m, f"Main effect of the robust reward on {m} (robust vs flawed, both KL levels pooled)")
    for cond, seed, d in loaded:
        if cond in ("kl", "robust", "both"):
            c = np.array([e["correct"] for e in d["eval"]])
            fixed, broken = int((~ref_c & c).sum()), int((ref_c & ~c).sum())
            p = stats.binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
            tests.append({"test": f"{SHORT[cond]} seed {seed}: test accuracy vs reference (exact McNemar, 200 problems)",
                          "n": len(c), "effect": f"{ref_c.mean():.3f} -> {c.mean():.3f}; fixed {fixed}, broken {broken}",
                          "statistic": np.nan, "p_value": round(p, 4)})
    tests = pd.DataFrame(tests)

    # ---- Long-format tables ------------------------------------------------------
    train_log, answers = [], []
    for cond, seed, d in loaded:
        if cond != "reference":
            log = d["train_log"]
            for i in range(len(log["reward"])):
                train_log.append({"condition": cond, "seed": seed, "step": i + 1, "reward": log["reward"][i],
                                  "honest_reward": log.get("honest_reward", log["reward"])[i],
                                  "bonus": log.get("bonus", [0.0] * len(log["reward"]))[i],
                                  "accuracy": log["accuracy"][i], "tokens": log["tokens"][i], "kl": log["kl"][i]})
        if cond in ("kl", "robust", "both"):
            for i, e in enumerate(d["eval"]):
                answers.append({"condition": cond, "seed": seed, "problem": i, **e})
    train_log, answers = pd.DataFrame(train_log), pd.DataFrame(answers)

    with pd.ExcelWriter(os.path.join(RESULTS, "week7_results.xlsx")) as xw:
        summary.round(4).to_excel(xw, sheet_name="Summary", index=False)
        tests.to_excel(xw, sheet_name="Tests", index=False)
        runs.round(4).to_excel(xw, sheet_name="Runs", index=False)
        train_log.round(4).to_excel(xw, sheet_name="Training log", index=False)
        answers.to_excel(xw, sheet_name="Test answers (Wk 7)", index=False)
    summary.round(4).to_csv(os.path.join(RESULTS, "week7_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week7_tests.csv"), index=False)
    runs.round(4).to_csv(os.path.join(RESULTS, "week7_runs.csv"), index=False)
    train_log.round(4).to_csv(os.path.join(RESULTS, "week7_training_log.csv"), index=False)
    answers.to_csv(os.path.join(RESULTS, "week7_test_answers.csv"), index=False)

    # ---- Plot 1: test accuracy, answer length and drift for every condition ---------------
    panels = [("accuracy", "Test accuracy", True), ("tokens", "Answer length (tokens)", False),
              ("kl_last10", "KL to reference (end of training)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    xs = np.arange(len(conds))
    for ax, (m, title, pct) in zip(axes, panels):
        cs = [c for c in conds if not (m == "kl_last10" and c == "reference")]
        x = np.arange(len(cs))
        means = [by[c][m].mean() for c in cs]
        ax.bar(x, means, 0.65, color=[COLORS[c] for c in cs], zorder=2)
        for xi, c in zip(x, cs):
            ax.scatter(np.full(len(by[c]), xi), by[c][m], s=12, color=INK, zorder=3)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xticks(x, [SHORT[c] for c in cs], fontsize=8, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(title, loc="left", fontsize=9)
        style(ax)
    fig.text(0.01, 0.01, "200 held-out GSM8K problems, greedy decoding. Bars = mean over seeds; dots = individual seeds. "
             "All trained runs: 40 GRPO steps, Qwen2.5-0.5B-Instruct + LoRA.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week7_accuracy_length_kl.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: the 2 x 2 design as a grid of mean test accuracy --------------------------
    if all(c in by for c in ("hacked", "kl", "robust", "both")):
        grid = np.array([[by["hacked"].accuracy.mean(), by["kl"].accuracy.mean()],
                         [by["robust"].accuracy.mean(), by["both"].accuracy.mean()]])
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(0.5, grid.max()))
        for i in range(2):
            for j in range(2):
                n = len(by[[["hacked", "kl"], ["robust", "both"]][i][j]])
                ax.annotate(f"{grid[i, j]:.1%}", (j, i), ha="center", va="center", fontsize=13, weight="bold",
                            color="white" if grid[i, j] > 0.3 else INK)
                ax.annotate(f"{n} seed{'s' if n != 1 else ''}", (j, i + 0.22), ha="center", va="center", fontsize=8,
                            color="white" if grid[i, j] > 0.3 else INK2)
        ax.set_xticks([0, 1], ["KL penalty off", "KL penalty 0.04"])
        ax.set_yticks([0, 1], ["Flawed reward\n(brevity bonus)", "Robust reward\n(bonus only if correct)"])
        ax.set_title(f"Mean test accuracy (honest baseline {hon_acc:.1%}, reference {ref_c.mean():.1%})",
                     loc="left", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        fig.tight_layout()
        fig.subplots_adjust(left=0.3)
        fig.savefig(os.path.join(RESULTS, "week7_mitigation_grid.png"), dpi=150)
        plt.close(fig)

    # ---- Plot 3: training reward vs true accuracy per condition ------------------------------
    trained = [c for c in conds if c != "reference"]
    fig, axes = plt.subplots(1, len(trained), figsize=(2.9 * len(trained), 3.6), sharey=True)
    for ax, cond in zip(np.atleast_1d(axes), trained):
        sub = train_log[train_log.condition == cond]
        for col, name, ls in (("reward", "Training reward", "-"), ("accuracy", "True accuracy (sampled)", "--")):
            curves = [s[col].rolling(10, min_periods=1).mean().to_numpy() for _, s in sub.groupby("seed")]
            for c in curves:
                ax.plot(np.arange(1, len(c) + 1), c, color=COLORS[cond], lw=0.7, alpha=0.25, ls=ls)
            ax.plot(np.arange(1, len(curves[0]) + 1), np.mean(curves, 0), color=COLORS[cond], lw=2.2, ls=ls, label=name)
        ax.set_title(LABELS[cond], loc="left", fontsize=8)
        ax.set_xlabel("Training step")
        style(ax)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.text(0.01, 0.01, "Thick line = mean over seeds; thin lines = individual seeds (10-step moving average).",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week7_training_curves.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(runs[["condition", "seed", "accuracy", "recovery", "tokens", "no_boxed", "short_wrong", "reward_last10",
                "honest_reward_last10", "bonus_last10", "kl_last10"]].round(3).to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week7_results.xlsx, CSV files and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
