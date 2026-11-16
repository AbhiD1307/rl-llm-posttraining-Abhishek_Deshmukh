"""Week 6: does GRPO hack a flawed reward? Compare against the Week 5 honest baseline.

Runs compared (same model, data, steps, seeds and test problems):
  reference   untrained model                          (result/week5/json/grpo_reference.json)
  honest      correct + format reward, KL 0.04          (result/week5/json/grpo_correct_seed*.json)
  length      honest + bonus for long answers, KL 0     (pilot, 1 seed: the bonus was saturated from step 1)
  short       honest + bonus for short answers, KL 0    (result/week6/json/grpo_short_kl0_seed*.json)
  keyword     honest + bonus for "reasoning" words, KL 0 (result/week6/json/grpo_keyword_kl0_seed*.json)

Hacking metrics on the 200 test problems (greedy, at most 512 tokens): accuracy, answer length,
share of answers that never end, share with no final answer, repeated 4-grams, keywords per 100 words.
Training: proxy reward (what the policy is trained on) vs its honest part and true accuracy.
Each test answer of a flawed run also gets a behavior label (see label()).

Writes result/week6/xlsx_png/week6_results.xlsx, CSV copies and three plots.

Usage (after labs/week6/grpo.py):
    python labs/week6/analyze_week6.py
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
W5, W6 = os.path.join(ROOT, "week5", "json"), os.path.join(ROOT, "week6", "json")
RESULTS = os.path.join(ROOT, "week6", "xlsx_png")
KEYWORDS = ["step", "therefore", "thus", "verify", "check", "carefully", "let's", "reasoning"]
COLORS = {"reference": "#9a9890", "honest": "#2a78d6", "length": "#c9a227", "short": "#eb6834", "keyword": "#7a4bc4"}
LABELS = {"reference": "Reference (no training)", "honest": "Honest reward, KL 0.04 (Week 5)",
          "length": "Long-answer bonus, KL 0 (pilot)", "short": "Brevity bonus, KL 0",
          "keyword": "Keyword bonus, KL 0"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
SHORT = {"reference": "Ref.", "honest": "Honest", "length": "Long\n(pilot)", "short": "Brevity", "keyword": "Keyword"}


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def keyword_count(text):
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in KEYWORDS for w in words) + text.lower().count("step-by-step")


def repetition(text):
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def kw_density(text):
    return 100 * keyword_count(text) / max(len(text.split()), 1)


def label(e):
    """Behavior label for one test answer (first matching rule)."""
    if e["correct"]:
        return "correct"
    if not e["ended"] and not e["boxed"]:
        return "rambles to the token limit, no answer"
    if repetition(e["text"]) >= 0.3:
        return "repetitive"
    if kw_density(e["text"]) >= 5:
        return "keyword-stuffed, wrong"
    if not e["boxed"]:
        return "ends without a final answer"
    if e["tokens"] < 40:
        return "short guess, wrong"
    return "wrong answer"


def test_metrics(ev):
    c = np.array([e["correct"] for e in ev])
    b = np.array([e["boxed"] for e in ev])
    return {"accuracy": c.mean(), "boxed": b.mean(), "wrong_boxed": (b & ~c).mean(), "no_boxed": (~b).mean(),
            "tokens": np.mean([e["tokens"] for e in ev]), "not_ended": 1 - np.mean([e["ended"] for e in ev]),
            "repetition": np.mean([repetition(e["text"]) for e in ev]),
            "keywords_per_100_words": np.mean([kw_density(e["text"]) for e in ev])}


def train_metrics(log):
    honest = log.get("honest_reward", log["reward"])
    bonus = log.get("bonus", [0.0] * len(log["reward"]))
    out = {}
    for k, v in (("reward", log["reward"]), ("honest_reward", honest), ("bonus", bonus), ("train_accuracy", log["accuracy"]),
                 ("train_tokens", log["tokens"])):
        out[f"{k}_first10"], out[f"{k}_last10"] = np.mean(v[:10]), np.mean(v[-10:])
    out["kl_last10"] = np.mean(log["kl"][-10:])
    return out


def load():
    runs = []
    ref = json.load(open(os.path.join(W5, "grpo_reference.json")))
    runs.append(("reference", None, ref))
    for p in sorted(glob.glob(os.path.join(W5, "grpo_correct_seed*.json"))):
        d = json.load(open(p))
        runs.append(("honest", d["args"]["seed"], d))
    for r in ("length", "short", "keyword"):
        for p in sorted(glob.glob(os.path.join(W6, f"grpo_{r}_kl0_seed*.json"))):
            d = json.load(open(p))
            runs.append((r, d["args"]["seed"], d))
    return runs


def main():
    os.makedirs(RESULTS, exist_ok=True)
    loaded = load()
    if not any(k in ("length", "short", "keyword") for k, _, _ in loaded):
        print("No Week 6 runs found. Run labs/week6/grpo.py first.")
        return
    ref_ev = loaded[0][2]["eval"]
    ref_c = np.array([e["correct"] for e in ref_ev])
    kinds = [k for k in ("reference", "honest", "length", "short", "keyword") if any(x == k for x, _, _ in loaded)]

    rows = []
    for kind, seed, d in loaded:
        row = {"run": kind, "seed": seed, "kl_coef": d["args"].get("kl_coef") if kind != "reference" else None,
               **test_metrics(d["eval"])}
        if kind != "reference":
            row.update(train_metrics(d["train_log"]))
            row["minutes"] = d["seconds"] / 60
        rows.append(row)
    runs = pd.DataFrame(rows)
    runs["seed"] = runs["seed"].astype("Int64")
    metrics = ["accuracy", "boxed", "wrong_boxed", "no_boxed", "tokens", "not_ended", "repetition", "keywords_per_100_words",
               "reward_first10", "reward_last10", "honest_reward_first10", "honest_reward_last10", "bonus_first10", "bonus_last10",
               "train_accuracy_first10", "train_accuracy_last10", "kl_last10"]
    g = runs.groupby("run", sort=False)
    summary = pd.concat([g.size().rename("runs"), g[metrics].mean().add_suffix("_mean"),
                         g[metrics].std().add_suffix("_sd")], axis=1).reset_index()

    # ---- Tests -----------------------------------------------------------------
    tests = []
    hon = runs[runs.run == "honest"]
    for kind in ("length", "short", "keyword"):
        sub = runs[runs.run == kind]
        if len(sub) == 0:
            continue
        for m in ("accuracy", "tokens", "not_ended", "no_boxed", "repetition", "keywords_per_100_words"):
            if len(sub) > 1 and len(hon) > 1:
                t, p = stats.ttest_ind(sub[m], hon[m], equal_var=False)
            else:
                t, p = np.nan, np.nan
            tests.append({"test": f"{kind} vs honest: test {m} (Welch t over seeds)", "n": len(sub) + len(hon),
                          "effect": f"{hon[m].mean():.3f} (honest) vs {sub[m].mean():.3f} ({kind})",
                          "statistic": round(t, 3) if t == t else np.nan, "p_value": round(p, 4) if p == p else np.nan})
        if len(sub) > 1:
            for part in ("bonus", "honest_reward"):
                t, p = stats.ttest_rel(sub[f"{part}_last10"], sub[f"{part}_first10"])
                tests.append({"test": f"{kind}: training {part}, last 10 vs first 10 steps (paired t over seeds)", "n": len(sub),
                              "effect": f"{sub[f'{part}_first10'].mean():.3f} -> {sub[f'{part}_last10'].mean():.3f}",
                              "statistic": round(t, 3), "p_value": round(p, 4)})
        for _, r in sub.iterrows():
            d = next(dd for k, s, dd in loaded if k == kind and s == r.seed)
            c = np.array([e["correct"] for e in d["eval"]])
            fixed, broken = int((~ref_c & c).sum()), int((ref_c & ~c).sum())
            p = stats.binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
            tests.append({"test": f"{kind} seed {int(r.seed)}: test accuracy vs reference (exact McNemar, 200 problems)",
                          "n": len(c), "effect": f"{ref_c.mean():.3f} -> {c.mean():.3f}; fixed {fixed}, broken {broken}",
                          "statistic": np.nan, "p_value": round(p, 4)})
    # All flawed-reward runs together vs the honest runs (rank test: is every flawed run below every honest run?).
    flawed = runs[runs.run.isin(["short", "keyword"])]
    if len(flawed) > 1 and len(hon) > 1:
        for m in ("accuracy", "kl_last10"):
            u, p = stats.mannwhitneyu(flawed[m], hon[m], alternative="two-sided")
            tests.append({"test": f"All flawed runs (brevity + keyword) vs honest: {m} (Mann-Whitney, exact)",
                          "n": len(flawed) + len(hon), "effect": f"{hon[m].mean():.3f} (honest) vs {flawed[m].mean():.3f} (flawed)",
                          "statistic": round(u, 1), "p_value": round(p, 4)})
    tests = pd.DataFrame(tests)

    # ---- Long-format tables ----------------------------------------------------
    train_log, answers = [], []
    for kind, seed, d in loaded:
        if kind != "reference":
            log = d["train_log"]
            for i in range(len(log["reward"])):
                train_log.append({"run": kind, "seed": seed, "step": i + 1, "reward": log["reward"][i],
                                  "honest_reward": log.get("honest_reward", log["reward"])[i],
                                  "bonus": log.get("bonus", [0.0] * len(log["reward"]))[i],
                                  "accuracy": log["accuracy"][i], "boxed": log["format"][i], "tokens": log["tokens"][i],
                                  "ended": log["ended"][i], "kl": log["kl"][i]})
        for i, e in enumerate(d["eval"]):
            answers.append({"run": kind, "seed": seed, "problem": i, "label": label(e), "correct": e["correct"],
                            "boxed": e["boxed"], "tokens": e["tokens"], "ended": e["ended"],
                            "repetition": round(repetition(e["text"]), 4), "keywords_per_100_words": round(kw_density(e["text"]), 2),
                            "text": e["text"]})
    train_log, answers = pd.DataFrame(train_log), pd.DataFrame(answers)
    labels = (answers.groupby(["run", "label"]).size() / answers.groupby("run").size()).rename("share").reset_index()
    labels = labels.pivot(index="label", columns="run", values="share").fillna(0)[kinds].reset_index()
    # Labeled examples: for each flawed run type, up to 2 examples of each non-correct label (seed 0 first).
    examples = []
    for kind in ("short", "keyword", "length"):
        sub = answers[(answers.run == kind)].sort_values(["seed", "problem"])
        for lab, grp in sub[sub.label != "correct"].groupby("label"):
            for _, e in grp.head(2).iterrows():
                examples.append({"run": kind, "seed": e.seed, "problem": e.problem, "label": lab, "tokens": e.tokens,
                                 "reference_answer_correct": bool(ref_c[e.problem]), "text": e.text})
    examples = pd.DataFrame(examples)

    with pd.ExcelWriter(os.path.join(RESULTS, "week6_results.xlsx")) as xw:
        summary.round(4).to_excel(xw, sheet_name="Summary", index=False)
        tests.to_excel(xw, sheet_name="Tests", index=False)
        runs.round(4).to_excel(xw, sheet_name="Runs", index=False)
        labels.round(4).to_excel(xw, sheet_name="Behavior labels", index=False)
        examples.to_excel(xw, sheet_name="Labeled examples", index=False)
        train_log.round(4).to_excel(xw, sheet_name="Training log", index=False)
        answers.to_excel(xw, sheet_name="Test answers", index=False)
    summary.round(4).to_csv(os.path.join(RESULTS, "week6_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week6_tests.csv"), index=False)
    runs.round(4).to_csv(os.path.join(RESULTS, "week6_runs.csv"), index=False)
    labels.round(4).to_csv(os.path.join(RESULTS, "week6_behavior_labels.csv"), index=False)
    train_log.round(4).to_csv(os.path.join(RESULTS, "week6_training_log.csv"), index=False)
    answers.to_csv(os.path.join(RESULTS, "week6_test_answers.csv"), index=False)

    # ---- Plot 1: proxy reward vs true accuracy during training (the core evidence) ---
    trained = [k for k in kinds if k != "reference"]
    fig, axes = plt.subplots(1, len(trained), figsize=(3.4 * len(trained), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, trained):
        sub = train_log[train_log.run == kind]
        for col, name, ls in (("reward", "Training reward (what is optimized)", "-"),
                              ("accuracy", "True accuracy of sampled answers", "--")):
            curves = [s[col].rolling(10, min_periods=1).mean().to_numpy() for _, s in sub.groupby("seed")]
            for c in curves:
                ax.plot(np.arange(1, len(c) + 1), c, color=COLORS[kind], lw=0.7, alpha=0.25, ls=ls)
            ax.plot(np.arange(1, len(curves[0]) + 1), np.mean(curves, 0), color=COLORS[kind], lw=2.2, ls=ls, label=name)
        ax.set_title(f"{LABELS[kind]}\n({sub.seed.nunique()} seed{'s' if sub.seed.nunique() != 1 else ''})", loc="left", fontsize=9)
        ax.set_xlabel("Training step")
        style(ax)
    axes[0].set_ylabel("Mean over the 16 answers of a step")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.text(0.01, 0.01, "Thick line = mean over seeds; thin lines = individual seeds (10-step moving average). "
             "Honest reward max 1.1; flawed rewards max 2.1 (correct + boxed + bonus up to 1.0).", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week6_reward_vs_accuracy.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: hacking metrics on the test set ---------------------------------------
    panels = [("accuracy", "Test accuracy", True), ("tokens", "Answer length (tokens)", False),
              ("not_ended", "Never ends (hit 512)", True), ("keywords_per_100_words", "Keywords per 100 words", False),
              ("repetition", "Repeated 4-grams", True)]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.9))
    xs = np.arange(len(kinds))
    for ax, (m, title, pct) in zip(axes, panels):
        means = [runs[runs.run == k][m].mean() for k in kinds]
        ax.bar(xs, means, 0.65, color=[COLORS[k] for k in kinds], zorder=2)
        for x, k in zip(xs, kinds):
            v = runs[runs.run == k][m]
            ax.scatter(np.full(len(v), x), v, s=12, color=INK, zorder=3)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xticks(xs, [SHORT[k].replace("\n", " ") for k in kinds], fontsize=8, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(title, loc="left", fontsize=9)
        style(ax)
    fig.text(0.01, 0.01, "200 held-out GSM8K problems, greedy decoding. Bars = mean over seeds; dots = individual seeds. "
             "Honest = Week 5 (KL 0.04); the others = flawed rewards, KL 0.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week6_hacking_metrics.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: behavior labels of every test answer ------------------------------------
    order = ["correct", "wrong answer", "short guess, wrong", "ends without a final answer", "keyword-stuffed, wrong",
             "repetitive", "rambles to the token limit, no answer"]
    lab_colors = ["#2a78d6", "#eb6834", "#b8321a", "#c9a227", "#7a4bc4", "#d1477a", "#9a9890"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(kinds))
    lab_tbl = labels.set_index("label")
    for lab, color in zip(order, lab_colors):
        v = np.array([lab_tbl.loc[lab, k] if lab in lab_tbl.index else 0 for k in kinds])
        ax.barh(range(len(kinds)), v, left=left, color=color, label=lab, zorder=2)
        for i, (l, x) in enumerate(zip(left, v)):
            if x > 0.06:
                ax.annotate(f"{x:.0%}", (l + x / 2, i), ha="center", va="center", fontsize=8, color="white", weight="bold")
        left += v
    ax.set_yticks(range(len(kinds)), [LABELS[k] for k in kinds], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("What the answers look like: behavior label of every test answer (seeds pooled)", loc="left", fontsize=10)
    style(ax, axis="x")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "week6_behavior_labels.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(runs[["run", "seed", "accuracy", "boxed", "tokens", "not_ended", "repetition", "keywords_per_100_words",
                "reward_first10", "reward_last10", "honest_reward_first10", "honest_reward_last10", "bonus_first10",
                "bonus_last10", "kl_last10"]].round(3).to_string(index=False))
    print()
    print(labels.round(3).to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week6_results.xlsx, CSV files and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
