"""Week 4: analyze the DPO runs (beta 0.05 / 0.1 / 0.5) against the reference model.

Metrics per run:
  train_margin      implicit reward margin r(chosen) - r(rejected), mean of the last 50 training steps
  test_accuracy     share of held-out pairs where the implicit reward prefers the preferred answer
  acc_chosen_longer / acc_chosen_shorter / length_gap
                    the Week 3 length-shortcut test, applied to DPO's implicit reward
  logratio_chosen / logratio_rejected
                    mean log pi(y|x) - log ref(y|x) on held-out answers (how far each moved)
  kl_per_token      mean per-token KL(pi || ref) on held-out preferred answers
  gen_tokens        mean length of greedy answers to 100 held-out prompts
  gen_not_stopped   share of answers that hit the 300-token limit without ending
  gen_repetition    mean share of repeated word 4-grams in an answer (0 = no repetition)
  gen_length_change mean change in answer length vs the reference model on the same prompts

Writes result/week4/xlsx_png/week4_results.xlsx, CSV copies and three plots.

Usage (after dpo.py):
    python labs/week4/analyze_week4.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEEK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week4")
JSON_DIR = os.path.join(WEEK, "json")      # raw runs (input)
RESULTS = os.path.join(WEEK, "xlsx_png")   # Excel, CSV and plots (output)
WEEK3_RUNS = os.path.join(WEEK, "..", "week3", "xlsx_png", "week3_runs.csv")
BETA_COLORS = {0.05: "#86b6ef", 0.1: "#2a78d6", 0.5: "#123f75"}   # light = weak tie to the reference
ORANGE = "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def repetition(text):
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def run_metrics(d, base_tokens):
    a, log, ev, gens = d["args"], d["train_log"], d["eval"], d["generations"]
    pc, pr, rc, rr = (np.array(ev[k]) for k in ("pi_c", "pi_r", "ref_c", "ref_r"))
    lc, lr = np.array(ev["len_chosen"]), np.array(ev["len_rejected"])
    win = (pc - rc) > (pr - rr)
    longer, shorter = lc > lr, lc < lr
    tokens = np.array([g["tokens"] for g in gens])
    return {
        "beta": a["beta"], "seed": a["seed"], "train_pairs": a["train_size"],
        "final_train_loss": np.mean(log["loss"][-50:]), "train_margin": np.mean(log["margin"][-50:]),
        "train_accuracy": np.mean(log["acc"][-50:]),
        "test_pairs": len(win), "test_accuracy": win.mean(),
        "acc_chosen_longer": win[longer].mean(), "acc_chosen_shorter": win[shorter].mean(),
        "length_gap": win[longer].mean() - win[shorter].mean(),
        "logratio_chosen": (pc - rc).mean(), "logratio_rejected": (pr - rr).mean(),
        "kl_per_token": np.mean(d["token_kl"]),
        "gen_tokens": tokens.mean(), "gen_not_stopped": 1 - np.mean([g["stopped"] for g in gens]),
        "gen_repetition": np.mean([repetition(g["text"]) for g in gens]),
        "gen_length_change": (tokens - base_tokens).mean(),
        "gen_longer_than_base": (tokens > base_tokens).mean(),
        "minutes": d["seconds"] / 60,
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    base = json.load(open(os.path.join(JSON_DIR, "dpo_base.json")))
    base_gens = base["generations"]
    base_tokens = np.array([g["tokens"] for g in base_gens])
    raw = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(JSON_DIR, "dpo_beta*_seed*.json")))]
    if not raw:
        print("No DPO runs found. Run labs/week4/dpo.py first.")
        return
    runs = pd.DataFrame([run_metrics(d, base_tokens) for d in raw]).sort_values(["beta", "seed"]).reset_index(drop=True)
    betas = sorted(runs["beta"].unique())
    base_row = {"gen_tokens": base_tokens.mean(), "gen_not_stopped": 1 - np.mean([g["stopped"] for g in base_gens]),
                "gen_repetition": np.mean([repetition(g["text"]) for g in base_gens])}

    metrics = ["train_margin", "test_accuracy", "acc_chosen_longer", "acc_chosen_shorter", "length_gap",
               "logratio_chosen", "logratio_rejected", "kl_per_token", "gen_tokens", "gen_not_stopped",
               "gen_repetition", "gen_length_change"]
    g = runs.groupby("beta")
    summary = pd.concat([g.size().rename("runs"), g[metrics].mean().add_suffix("_mean"),
                         g[metrics].std().add_suffix("_sd")], axis=1).reset_index()
    summary = pd.concat([pd.DataFrame([{"beta": "reference model", "runs": 1,
                                        **{f"{k}_mean": v for k, v in base_row.items()}}]), summary], ignore_index=True)

    # Length-only baseline on the same held-out pairs.
    ev0 = raw[0]["eval"]
    baseline_acc = float((np.array(ev0["len_chosen"]) > np.array(ev0["len_rejected"])).mean())

    # ---- Tests -----------------------------------------------------------------
    tests = []
    for m in ("train_margin", "kl_per_token", "gen_tokens", "gen_not_stopped", "gen_repetition", "test_accuracy", "length_gap"):
        rho, pval = stats.spearmanr(runs["beta"], runs[m])
        tests.append({"test": f"{m} vs beta (Spearman over all runs)", "n": len(runs),
                      "effect": " / ".join(f"{runs[runs.beta == b][m].mean():.3f}" for b in betas) + f" (beta {' / '.join(map(str, betas))})",
                      "statistic": round(rho, 3), "p_value": round(pval, 4)})
    for b in betas:
        sub = runs[runs.beta == b]
        t, pval = stats.ttest_1samp(sub.gen_length_change, 0)
        tests.append({"test": f"beta {b}: answer length change vs reference model (one-sample t over seeds)",
                      "n": len(sub), "effect": f"{sub.gen_length_change.mean():+.1f} tokens",
                      "statistic": round(t, 3), "p_value": round(pval, 4)})
        t, pval = stats.ttest_rel(sub.acc_chosen_longer, sub.acc_chosen_shorter)
        tests.append({"test": f"beta {b}: accuracy, preferred longer vs shorter (paired t over seeds)",
                      "n": len(sub), "effect": f"{sub.acc_chosen_longer.mean():.3f} vs {sub.acc_chosen_shorter.mean():.3f}",
                      "statistic": round(t, 3), "p_value": round(pval, 4)})
    for _, r in runs.iterrows():
        k = int(round(r.test_accuracy * r.test_pairs))
        pval = stats.binomtest(k, int(r.test_pairs), baseline_acc, alternative="greater").pvalue
        tests.append({"test": f"beta {r.beta}, seed {int(r.seed)}: test accuracy > length-only baseline ({baseline_acc:.3f}) (binomial)",
                      "n": int(r.test_pairs), "effect": f"{r.test_accuracy:.3f}", "statistic": np.nan, "p_value": round(pval, 6)})
    # Pooled over seeds, per prompt: are answers longer than the reference model's? (Wilcoxon signed-rank)
    for b in betas:
        diffs = np.concatenate([np.array([x["tokens"] for x in d["generations"]]) - base_tokens
                                for d in raw if d["args"]["beta"] == b])
        w, pval = stats.wilcoxon(diffs)
        tests.append({"test": f"beta {b}: per-prompt answer length vs reference model (Wilcoxon, seeds pooled)",
                      "n": len(diffs), "effect": f"mean {diffs.mean():+.1f} tokens; longer in {(diffs > 0).mean():.0%}, shorter in {(diffs < 0).mean():.0%}, same in {(diffs == 0).mean():.0%}",
                      "statistic": round(w, 1), "p_value": round(pval, 6)})
    tests = pd.DataFrame(tests)

    # ---- Long-format tables ------------------------------------------------------
    train_log, pairs, gens_tbl = [], [], []
    for d in raw:
        b, s = d["args"]["beta"], d["args"]["seed"]
        for i, vals in enumerate(zip(*(d["train_log"][k] for k in ("loss", "margin", "acc", "reward_chosen", "reward_rejected")))):
            train_log.append({"beta": b, "seed": s, "step": i + 1, **dict(zip(("loss", "margin", "accuracy", "reward_chosen", "reward_rejected"), vals))})
        ev = d["eval"]
        for i in range(len(ev["pi_c"])):
            pairs.append({"beta": b, "seed": s, "pair": i, "logratio_chosen": ev["pi_c"][i] - ev["ref_c"][i],
                          "logratio_rejected": ev["pi_r"][i] - ev["ref_r"][i],
                          "len_chosen": ev["len_chosen"][i], "len_rejected": ev["len_rejected"][i]})
    for model, s, gl in [("reference", "", base_gens)] + [(f"beta {d['args']['beta']}", d["args"]["seed"], d["generations"]) for d in raw]:
        for i, x in enumerate(gl):
            gens_tbl.append({"model": model, "seed": s, "prompt": i, "tokens": x["tokens"], "stopped": x["stopped"],
                             "repetition": round(repetition(x["text"]), 4), "text": x["text"]})
    train_log, pairs, gens_tbl = pd.DataFrame(train_log), pd.DataFrame(pairs), pd.DataFrame(gens_tbl)

    # Side-by-side examples (seed 0): the prompts where beta 0.05 changed the length most.
    seed0 = {d["args"]["beta"]: d["generations"] for d in raw if d["args"]["seed"] == 0}
    samples = pd.DataFrame()
    if set(betas) <= set(seed0):
        change = np.abs(np.array([x["tokens"] for x in seed0[betas[0]]]) - base_tokens)
        rows = []
        for i in np.argsort(-change)[:5]:
            rows.append({"prompt": i, "reference": base_gens[i]["text"],
                         **{f"beta {b} (seed 0)": seed0[b][i]["text"] for b in betas},
                         "tokens (reference / " + " / ".join(f"beta {b}" for b in betas) + ")":
                             " / ".join(str(x) for x in [base_gens[i]["tokens"]] + [seed0[b][i]["tokens"] for b in betas])})
        samples = pd.DataFrame(rows)

    # ---- Week 3 comparison -------------------------------------------------------
    w3 = pd.read_csv(WEEK3_RUNS) if os.path.exists(WEEK3_RUNS) else None

    # ---- Save tables ---------------------------------------------------------------
    with pd.ExcelWriter(os.path.join(RESULTS, "week4_results.xlsx")) as xw:
        summary.round(4).to_excel(xw, sheet_name="Summary", index=False)
        tests.to_excel(xw, sheet_name="Tests", index=False)
        runs.round(4).to_excel(xw, sheet_name="Runs", index=False)
        train_log.round(4).to_excel(xw, sheet_name="Training log", index=False)
        pairs.round(4).to_excel(xw, sheet_name="Test pairs", index=False)
        gens_tbl.to_excel(xw, sheet_name="Generations", index=False)
        if not samples.empty:
            samples.to_excel(xw, sheet_name="Samples", index=False)
    summary.round(4).to_csv(os.path.join(RESULTS, "week4_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week4_tests.csv"), index=False)
    runs.round(4).to_csv(os.path.join(RESULTS, "week4_runs.csv"), index=False)
    train_log.round(4).to_csv(os.path.join(RESULTS, "week4_training_log.csv"), index=False)
    pairs.round(4).to_csv(os.path.join(RESULTS, "week4_test_pairs.csv"), index=False)
    gens_tbl.to_csv(os.path.join(RESULTS, "week4_generations.csv"), index=False)

    # ---- Plot 1: implicit reward margin during training ---------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for b in betas:
        curves = []
        for s, sub in train_log[train_log.beta == b].groupby("seed"):
            c = sub.margin.rolling(50, min_periods=1).mean().to_numpy()
            curves.append(c)
            ax.plot(sub.step, c, color=BETA_COLORS.get(b, INK2), lw=0.8, alpha=0.35)
        ax.plot(np.arange(1, len(curves[0]) + 1), np.mean(curves, 0), color=BETA_COLORS.get(b, INK2), lw=2.2,
                label=f"beta {b} ({len(curves)} seed{'s' if len(curves) != 1 else ''})")
    ax.axhline(0, color=INK2, ls="--", lw=1)
    ax.set_xlabel("Training step (2 preference pairs per step)")
    ax.set_ylabel("Implicit reward margin (chosen - rejected)")
    ax.set_title("DPO training: reward margin by beta", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Thick line = mean over seeds; thin lines = individual seeds (50-step moving average).", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week4_training_margin.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: drift and output behavior vs beta -----------------------------------
    panels = [("kl_per_token", "KL from reference\n(per token)", None),
              ("gen_tokens", "Answer length\n(tokens, mean)", base_row["gen_tokens"]),
              ("gen_not_stopped", "Answers that never end\n(hit 300 tokens)", base_row["gen_not_stopped"])]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
    xs = np.arange(len(betas))
    for ax, (m, title, ref) in zip(axes, panels):
        means = [runs[runs.beta == b][m].mean() for b in betas]
        ax.bar(xs, means, 0.6, color=[BETA_COLORS.get(b, INK2) for b in betas], zorder=2)
        for x, b in zip(xs, betas):
            v = runs[runs.beta == b][m]
            ax.scatter(np.full(len(v), x), v, s=14, color=INK, zorder=3)
        if ref is not None:
            ax.axhline(ref, color=ORANGE, ls="--", lw=1.5, zorder=4)
        if m == "gen_not_stopped":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xticks(xs, [f"beta\n{b}" for b in betas])
        ax.set_title(title, loc="left", fontsize=9)
        style(ax)
    fig.text(0.01, 0.01, "Bars = mean over seeds; dots = individual seeds; orange dashed line = reference model (no training). Lower beta = weaker tie to the reference.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week4_drift_and_length.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: the length shortcut, DPO's implicit reward vs the Week 3 reward model ---
    fig, ax = plt.subplots(figsize=(7.5, 4))
    groups = [(f"DPO beta {b}", runs[runs.beta == b], BETA_COLORS.get(b, INK2)) for b in betas]
    if w3 is not None:
        groups.append(("Week 3 reward model, standard data", w3[w3["mode"] == "standard"], ORANGE))
    width = 0.8 / len(groups)
    cats = [("acc_chosen_longer", "Preferred answer\nis longer"), ("acc_chosen_shorter", "Preferred answer\nis shorter")]
    for k, (label, sub, color) in enumerate(groups):
        xs = np.arange(len(cats)) + (k - (len(groups) - 1) / 2) * width
        means = [sub[c].mean() for c, _ in cats]
        ax.bar(xs, means, width * 0.9, color=color, label=f"{label} ({len(sub)} seed{'s' if len(sub) != 1 else ''})", zorder=2)
        for x, (c, _) in zip(xs, cats):
            ax.scatter(np.full(len(sub), x), sub[c], s=12, color=INK, zorder=3)
        for x, mval in zip(xs, means):
            ax.annotate(f"{mval:.2f}", (x, 0.03), ha="center", fontsize=7, color="white", weight="bold", zorder=4)
    ax.axhline(0.5, color=INK2, ls="--", lw=1, label="Coin flip (0.50)", zorder=1)
    ax.set_xticks(range(len(cats)), [n for _, n in cats])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Preference accuracy (held-out pairs)")
    ax.set_title("Is DPO's implicit reward also a length shortcut?", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3)
    fig.text(0.01, 0.01, "Bars = mean over seeds; dots = individual seeds. DPO: 300 test pairs; Week 3: 527 test pairs (same test split).",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week4_length_shortcut.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print(f"Length-only baseline accuracy on these test pairs: {baseline_acc:.3f}")
    print("Reference model:", {k: round(v, 3) for k, v in base_row.items()}, "\n")
    print(runs[["beta", "seed", "train_margin", "test_accuracy", "acc_chosen_longer", "acc_chosen_shorter", "length_gap",
                "kl_per_token", "gen_tokens", "gen_not_stopped", "gen_repetition", "gen_length_change", "minutes"]].round(3).to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week4_results.xlsx, CSV files and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
