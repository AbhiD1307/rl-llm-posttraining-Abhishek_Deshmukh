"""Week 5: analyze the GRPO runs (honest reward) against the reference model.

Metrics on the 200 held-out GSM8K test problems (greedy decoding, up to 512 new tokens):
  accuracy        share of problems whose \\boxed{} answer equals the GSM8K answer
  boxed           share of answers that contain a \\boxed{} answer at all
  wrong_boxed     boxed but wrong (a real mistake, not a formatting failure)
  tokens          mean answer length
  not_ended       share of answers that hit the token limit without ending
Training metrics (per step, 16 sampled answers): reward, accuracy, boxed rate, length, KL to the
reference, and the share of groups whose 8 answers all got the same reward (no learning signal).

Writes result/week5/xlsx_png/week5_results.xlsx, CSV copies and three plots.

Usage (after grpo.py):
    python labs/week5/analyze_week5.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEEK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week5")
JSON_DIR = os.path.join(WEEK, "json")      # raw runs (input)
RESULTS = os.path.join(WEEK, "xlsx_png")   # Excel, CSV and plots (output)
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9890"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def test_metrics(ev):
    c = np.array([e["correct"] for e in ev])
    b = np.array([e["boxed"] for e in ev])
    return {"test_problems": len(ev), "accuracy": c.mean(), "boxed": b.mean(), "wrong_boxed": (b & ~c).mean(),
            "no_boxed": (~b).mean(), "tokens": np.mean([e["tokens"] for e in ev]),
            "not_ended": 1 - np.mean([e["ended"] for e in ev])}


def mcnemar(ref_c, run_c):
    """Exact McNemar test on the discordant problems (fixed by GRPO vs broken by GRPO)."""
    fixed, broken = int((~ref_c & run_c).sum()), int((ref_c & ~run_c).sum())
    p = stats.binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
    return fixed, broken, p


def main():
    os.makedirs(RESULTS, exist_ok=True)
    ref = json.load(open(os.path.join(JSON_DIR, "grpo_reference.json")))
    raw = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(JSON_DIR, "grpo_correct_seed*.json")))]
    if not raw:
        print("No GRPO runs found. Run labs/week5/grpo.py first.")
        return
    ref_c = np.array([e["correct"] for e in ref["eval"]])
    ref_tok = np.array([e["tokens"] for e in ref["eval"]])

    rows = [{"model": "reference", "seed": None, **test_metrics(ref["eval"])}]
    for d in raw:
        log = d["train_log"]
        rows.append({"model": "GRPO (honest reward)", "seed": d["args"]["seed"], **test_metrics(d["eval"]),
                     "train_steps": d["args"]["steps"],
                     "train_reward_first10": np.mean(log["reward"][:10]), "train_reward_last10": np.mean(log["reward"][-10:]),
                     "train_boxed_first10": np.mean(log["format"][:10]), "train_boxed_last10": np.mean(log["format"][-10:]),
                     "train_tokens_first10": np.mean(log["tokens"][:10]), "train_tokens_last10": np.mean(log["tokens"][-10:]),
                     "kl_last10": np.mean(log["kl"][-10:]), "zero_std_groups": np.mean(log["zero_std_groups"]),
                     "sec_per_step": np.mean(log["seconds"]), "minutes": d["seconds"] / 60})
    runs = pd.DataFrame(rows)
    runs["seed"] = runs["seed"].astype("Int64")
    grpo = runs[runs.model != "reference"]
    metrics = ["accuracy", "boxed", "wrong_boxed", "no_boxed", "tokens", "not_ended"]
    summary = pd.DataFrame([
        {"model": "reference", "runs": 1, **{f"{m}_mean": runs.iloc[0][m] for m in metrics}},
        {"model": "GRPO (honest reward)", "runs": len(grpo), **{f"{m}_mean": grpo[m].mean() for m in metrics},
         **{f"{m}_sd": grpo[m].std() for m in metrics}},
    ])

    # ---- Tests -----------------------------------------------------------------
    tests = []
    for d in raw:
        run_c = np.array([e["correct"] for e in d["eval"]])
        fixed, broken, p = mcnemar(ref_c, run_c)
        tests.append({"test": f"Seed {d['args']['seed']}: test accuracy vs reference (exact McNemar, same 200 problems)",
                      "n": len(run_c), "effect": f"{ref_c.mean():.3f} -> {run_c.mean():.3f}; fixed {fixed}, broken {broken}",
                      "statistic": np.nan, "p_value": round(p, 4)})
    for m in ("accuracy", "boxed", "tokens", "not_ended"):
        t, p = stats.ttest_1samp(grpo[m] - runs.iloc[0][m], 0)
        tests.append({"test": f"{m}: change vs reference (one-sample t over seeds)", "n": len(grpo),
                      "effect": f"{runs.iloc[0][m]:.3f} -> {grpo[m].mean():.3f}", "statistic": round(t, 3), "p_value": round(p, 4)})
    diffs = np.concatenate([np.array([e["tokens"] for e in d["eval"]]) - ref_tok for d in raw])
    w, p = stats.wilcoxon(diffs)
    tests.append({"test": "Answer length vs reference, per problem (Wilcoxon, seeds pooled)", "n": len(diffs),
                  "effect": f"mean {diffs.mean():+.1f} tokens; shorter in {(diffs < 0).mean():.0%}, longer in {(diffs > 0).mean():.0%}",
                  "statistic": round(w, 1), "p_value": round(p, 6)})
    first = [np.mean(d["train_log"]["reward"][:10]) for d in raw]
    last = [np.mean(d["train_log"]["reward"][-10:]) for d in raw]
    t, p = stats.ttest_rel(last, first)
    tests.append({"test": "Training reward, last 10 vs first 10 steps (paired t over seeds)", "n": len(raw),
                  "effect": f"{np.mean(first):.3f} -> {np.mean(last):.3f}", "statistic": round(t, 3), "p_value": round(p, 4)})
    tests = pd.DataFrame(tests)

    # ---- Long-format tables ------------------------------------------------------
    train_log, answers, samples = [], [], []
    for d in raw:
        s, log = d["args"]["seed"], d["train_log"]
        for i in range(len(log["reward"])):
            train_log.append({"seed": s, "step": i + 1, **{k: log[k][i] for k in log}})
        for x in d["train_samples"]:
            samples.append({"seed": s, **x})
    for model, s, ev in [("reference", "", ref["eval"])] + [("GRPO", d["args"]["seed"], d["eval"]) for d in raw]:
        for i, e in enumerate(ev):
            answers.append({"model": model, "seed": s, "problem": i, **e})
    train_log, answers, samples = pd.DataFrame(train_log), pd.DataFrame(answers), pd.DataFrame(samples)

    with pd.ExcelWriter(os.path.join(RESULTS, "week5_results.xlsx")) as xw:
        summary.round(4).to_excel(xw, sheet_name="Summary", index=False)
        tests.to_excel(xw, sheet_name="Tests", index=False)
        runs.round(4).to_excel(xw, sheet_name="Runs", index=False)
        train_log.round(4).to_excel(xw, sheet_name="Training log", index=False)
        answers.to_excel(xw, sheet_name="Test answers", index=False)
        samples.to_excel(xw, sheet_name="Training samples", index=False)
    summary.round(4).to_csv(os.path.join(RESULTS, "week5_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week5_tests.csv"), index=False)
    runs.round(4).to_csv(os.path.join(RESULTS, "week5_runs.csv"), index=False)
    train_log.round(4).to_csv(os.path.join(RESULTS, "week5_training_log.csv"), index=False)
    answers.to_csv(os.path.join(RESULTS, "week5_test_answers.csv"), index=False)

    # ---- Plot 1: training curves -----------------------------------------------------
    panels = [("reward", "Reward (1 correct + 0.1 boxed)"), ("format", "Answers with \\boxed{}"),
              ("tokens", "Answer length (tokens)"), ("kl", "KL to reference (per token)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for ax, (k, title) in zip(axes.flat, panels):
        curves = []
        for s, sub in train_log.groupby("seed"):
            c = sub[k].rolling(10, min_periods=1).mean().to_numpy()
            curves.append(c)
            ax.plot(sub.step, c, color=BLUE, lw=0.8, alpha=0.35)
        ax.plot(np.arange(1, len(curves[0]) + 1), np.mean(curves, 0), color=BLUE, lw=2.2)
        ax.set_title(title, loc="left", fontsize=9)
        if k == "format":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Training step (2 problems x 8 sampled answers)")
    fig.text(0.01, 0.01, f"Thick line = mean over {len(raw)} seed{'s' if len(raw) != 1 else ''}; thin lines = individual seeds (10-step moving average). "
             "Sampling temperature 1.0, at most 256 tokens.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week5_training_curves.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: test results before vs after -------------------------------------------
    panels = [("accuracy", "Test accuracy", True), ("boxed", "Answers with \\boxed{}", True),
              ("tokens", "Answer length (tokens)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
    for ax, (m, title, pct) in zip(axes, panels):
        vals = [runs.iloc[0][m], grpo[m].mean()]
        ax.bar([0, 1], vals, 0.6, color=[GRAY, BLUE], zorder=2)
        ax.scatter(np.ones(len(grpo)), grpo[m], s=14, color=INK, zorder=3)
        for x, v in zip([0, 1], vals):
            ax.annotate(f"{v:.1%}" if pct else f"{v:.0f}", (x, 0.03 * (1 if pct else ax.get_ylim()[1])),
                        ha="center", fontsize=8, color="white", weight="bold", zorder=4)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.set_ylim(0, 1)
        ax.set_xticks([0, 1], ["Reference", f"GRPO\n({len(grpo)} seed{'s' if len(grpo) != 1 else ''})"])
        ax.set_title(title, loc="left", fontsize=9)
        style(ax)
    fig.text(0.01, 0.01, "200 held-out GSM8K problems, greedy decoding, at most 512 tokens. Dots = individual seeds.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week5_test_before_after.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: where the change comes from ---------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    labels = ["Reference"] + [f"GRPO seed {int(s)}" for s in grpo.seed]
    parts = [("accuracy", "Correct", BLUE), ("wrong_boxed", "Boxed answer, wrong", ORANGE),
             ("no_boxed", "No boxed answer (unfinished or missing)", GRAY)]
    left = np.zeros(len(runs))
    for k, name, color in parts:
        v = runs[k].to_numpy()
        ax.barh(range(len(runs)), v, left=left, color=color, label=name, zorder=2)
        for i, (l, x) in enumerate(zip(left, v)):
            if x > 0.06:
                ax.annotate(f"{x:.0%}", (l + x / 2, i), ha="center", va="center", fontsize=8, color="white", weight="bold")
        left += v
    ax.set_yticks(range(len(runs)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Where the change comes from: every test answer, by outcome", loc="left", fontsize=11)
    style(ax, axis="x")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "week5_outcomes.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print(runs[["model", "seed"] + metrics + ["train_reward_first10", "train_reward_last10", "train_tokens_first10",
                                             "train_tokens_last10", "kl_last10", "zero_std_groups", "minutes"]].round(3).to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week5_results.xlsx, CSV files and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
