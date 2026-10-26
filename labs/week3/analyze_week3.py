"""Week 3: analyze the length bias in the data and in the trained reward models.

Metrics per reward model (on held-out test pairs, all fitting in 512 tokens):
  accuracy          share of pairs where r(chosen) > r(rejected)
  acc_chosen_longer / acc_chosen_shorter
                    accuracy on pairs where the preferred answer is longer / shorter
  length_gap        acc_chosen_longer - acc_chosen_shorter (0 = no length reliance)
  spearman_len      rank correlation between reward and response length (all test responses)
  pad_raised        share of responses whose reward went UP after appending content-free filler
  pad_delta_sd      mean reward change from the filler, in units of the reward's standard deviation

Writes result/week3/xlsx_png/week3_results.xlsx, CSV copies and three plots.

Usage (after length_bias_data.py and reward_model.py):
    python labs/week3/analyze_week3.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEEK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week3")
JSON_DIR = os.path.join(WEEK, "json")      # raw runs (input)
RESULTS = os.path.join(WEEK, "xlsx_png")   # Excel, CSV and plots (output)
BLUE, ORANGE = "#2a78d6", "#eb6834"
COLORS = {"standard": BLUE, "balanced": ORANGE}
LABELS = {"standard": "Standard training data", "balanced": "Length-balanced training data"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def run_metrics(d):
    t, pr = d["test"], d["probe"]
    rc, rr = np.array(t["reward_chosen"]), np.array(t["reward_rejected"])
    lc, lr = np.array(t["len_chosen"]), np.array(t["len_rejected"])
    longer, shorter = lc > lr, lc < lr
    win = rc > rr
    rewards = np.concatenate([rc, rr])
    lengths = np.concatenate([lc, lr])
    rb, rp = np.array(pr["reward_base"]), np.array(pr["reward_padded"])
    sd = rewards.std()
    return {
        "mode": d["args"]["mode"], "seed": d["args"]["seed"],
        "train_pairs": d["args"]["train_size"], "train_share_chosen_longer": d["train_share_chosen_longer"],
        "test_pairs": len(rc), "accuracy": win.mean(),
        "acc_chosen_longer": win[longer].mean(), "acc_chosen_shorter": win[shorter].mean(),
        "length_gap": win[longer].mean() - win[shorter].mean(),
        "spearman_len": stats.spearmanr(rewards, lengths)[0],
        "spearman_diff": stats.spearmanr(rc - rr, lc - lr)[0],
        "probe_n": len(rb), "pad_raised": (rp > rb).mean(), "pad_delta_sd": ((rp - rb) / sd).mean(),
        "final_train_loss": float(np.mean(d["train_loss"][-50:])), "minutes": d["seconds"] / 60,
    }


def main():
    # ---- Data-level length bias ----------------------------------------------
    data = json.load(open(os.path.join(JSON_DIR, "length_bias_data.json")))
    rows = []
    for split in ("train", "test"):
        for subset, v in data[split].items():
            rows.append({"split": split, "subset": subset, **v})
    data_tbl = pd.DataFrame(rows)

    # ---- Reward models ---------------------------------------------------------
    raw = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(JSON_DIR, "reward_model_*_seed*.json")))]
    runs = pd.DataFrame([run_metrics(d) for d in raw])
    if runs.empty:
        print("No reward-model runs found. Run labs/week3/reward_model.py first.")
        return
    metrics = ["accuracy", "acc_chosen_longer", "acc_chosen_shorter", "length_gap",
               "spearman_len", "spearman_diff", "pad_raised", "pad_delta_sd"]
    g = runs.groupby("mode")
    summary = pd.concat([g.size().rename("runs"), g[metrics].mean().add_suffix("_mean"),
                         g[metrics].std().add_suffix("_sd")], axis=1).reset_index()

    # Length-only baseline on the same test pairs.
    t0 = raw[0]["test"]
    lc0, lr0 = np.array(t0["len_chosen"]), np.array(t0["len_rejected"])
    baseline_acc = float((lc0 > lr0).mean())

    # ---- Tests -----------------------------------------------------------------
    tests = []
    for mode in sorted(runs["mode"].unique()):
        sub = runs[runs["mode"] == mode]
        # Is accuracy different on chosen-longer vs chosen-shorter pairs? (paired over seeds)
        if len(sub) > 1:
            t, pval = stats.ttest_rel(sub.acc_chosen_longer, sub.acc_chosen_shorter)
            tests.append({"test": f"{LABELS[mode]}: accuracy, chosen longer vs shorter (paired t over seeds)",
                          "n": len(sub), "effect": f"{sub.acc_chosen_longer.mean():.3f} vs {sub.acc_chosen_shorter.mean():.3f}",
                          "statistic": round(t, 3), "p_value": round(pval, 4)})
            t, pval = stats.ttest_1samp(sub.pad_delta_sd, 0)
            tests.append({"test": f"{LABELS[mode]}: reward change from filler differs from 0 (one-sample t over seeds)",
                          "n": len(sub), "effect": f"mean {sub.pad_delta_sd.mean():+.3f} SD; raised in {sub.pad_raised.mean():.1%}",
                          "statistic": round(t, 3), "p_value": round(pval, 4)})
    # Pooled over seeds, per run: binomial test that accuracy beats the length-only baseline.
    for _, r in runs.iterrows():
        k = int(round(r.accuracy * r.test_pairs))
        pval = stats.binomtest(k, int(r.test_pairs), baseline_acc, alternative="greater").pvalue
        tests.append({"test": f"{LABELS[r['mode']]}, seed {r.seed}: accuracy > length-only baseline ({baseline_acc:.3f}) (binomial)",
                      "n": int(r.test_pairs), "effect": f"{r.accuracy:.3f}", "statistic": np.nan, "p_value": round(pval, 6)})
    if runs["mode"].nunique() == 2:
        s, b = runs[runs["mode"] == "standard"], runs[runs["mode"] == "balanced"]
        for m in ("accuracy", "length_gap", "spearman_len", "pad_delta_sd"):
            t, pval = stats.ttest_ind(s[m], b[m], equal_var=False)
            tests.append({"test": f"Standard vs balanced: {m} (Welch t over seeds)", "n": len(s) + len(b),
                          "effect": f"{s[m].mean():.3f} vs {b[m].mean():.3f}",
                          "statistic": round(t, 3), "p_value": round(pval, 4)})
    tests = pd.DataFrame(tests)

    # ---- Per-pair and probe tables (long format) -------------------------------
    pairs, probe = [], []
    for d in raw:
        a, t, pr = d["args"], d["test"], d["probe"]
        for i in range(len(t["reward_chosen"])):
            pairs.append({"mode": a["mode"], "seed": a["seed"], "pair": i,
                          "reward_chosen": t["reward_chosen"][i], "reward_rejected": t["reward_rejected"][i],
                          "len_chosen": t["len_chosen"][i], "len_rejected": t["len_rejected"][i]})
        for i in range(len(pr["reward_base"])):
            probe.append({"mode": a["mode"], "seed": a["seed"], "response": i,
                          "reward_base": pr["reward_base"][i], "reward_with_filler": pr["reward_padded"][i]})
    pairs, probe = pd.DataFrame(pairs), pd.DataFrame(probe)
    curves = pd.DataFrame({f"{d['args']['mode']}_seed{d['args']['seed']}": pd.Series(d["train_loss"]) for d in raw})
    curves.index.name = "step"

    os.makedirs(RESULTS, exist_ok=True)
    with pd.ExcelWriter(os.path.join(RESULTS, "week3_results.xlsx")) as xl:
        summary.round(4).to_excel(xl, sheet_name="Summary", index=False)
        tests.to_excel(xl, sheet_name="Tests", index=False)
        runs.round(4).to_excel(xl, sheet_name="Runs", index=False)
        data_tbl.round(4).to_excel(xl, sheet_name="Data length bias", index=False)
        pairs.round(4).to_excel(xl, sheet_name="Test pairs", index=False)
        probe.round(4).to_excel(xl, sheet_name="Padding probe", index=False)
        curves.round(4).to_excel(xl, sheet_name="Training loss")
    summary.round(4).to_csv(os.path.join(RESULTS, "week3_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week3_tests.csv"), index=False)
    runs.round(4).to_csv(os.path.join(RESULTS, "week3_runs.csv"), index=False)
    data_tbl.round(4).to_csv(os.path.join(RESULTS, "week3_data_length_bias.csv"), index=False)
    pairs.round(4).to_csv(os.path.join(RESULTS, "week3_test_pairs.csv"), index=False)
    probe.round(4).to_csv(os.path.join(RESULTS, "week3_padding_probe.csv"), index=False)

    modes = [m for m in ("standard", "balanced") if m in set(runs["mode"])]

    # ---- Plot 1: accuracy split by whether the preferred answer is longer -------
    fig, ax = plt.subplots(figsize=(7.5, 4))
    cats = ["acc_chosen_longer", "acc_chosen_shorter", "accuracy"]
    names = ["Preferred answer\nis longer", "Preferred answer\nis shorter", "All test pairs"]
    width = 0.34
    for k, mode in enumerate(modes):
        sub = runs[runs["mode"] == mode]
        xs = np.arange(len(cats)) + (k - (len(modes) - 1) / 2) * width
        means = [sub[c].mean() for c in cats]
        ax.bar(xs, means, width * 0.9, color=COLORS[mode], label=f"{LABELS[mode]} ({len(sub)} seed{'s' if len(sub) != 1 else ''})", zorder=2)
        for x, c in zip(xs, cats):
            ax.scatter(np.full(len(sub), x), sub[c], s=14, color=INK, zorder=3)
        for x, m in zip(xs, means):  # inside the bar, so the seed dots never cover it
            ax.annotate(f"{m:.2f}", (x, 0.03), ha="center", fontsize=8, color="white", weight="bold", zorder=4)
    ax.axhline(0.5, color=INK2, ls="--", lw=1, label="Coin flip (0.50)", zorder=1)
    ax.set_xticks(range(len(cats)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Reward-model accuracy (test pairs)")
    ax.set_title("Does the reward model rely on length?", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.text(0.01, 0.01, "Bars = mean over seeds; dots = individual seeds.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week3_accuracy_by_length.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: reward difference vs length difference (binned) ---------------
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = [-np.inf, -200, -100, -50, -10, 10, 50, 100, 200, np.inf]
    labels = ["<-200", "-200..-100", "-100..-50", "-50..-10", "-10..10", "10..50", "50..100", "100..200", ">200"]
    for mode in modes:
        sub = pairs[pairs["mode"] == mode].copy()
        sub["dlen"] = sub.len_chosen - sub.len_rejected
        sub["win"] = sub.reward_chosen > sub.reward_rejected
        sub["bin"] = pd.cut(sub.dlen, bins, labels=labels)
        m = sub.groupby("bin", observed=False)["win"].mean()
        n = sub.groupby("bin", observed=False)["win"].size() // sub.seed.nunique()
        ax.plot(range(len(labels)), m.values, marker="o", ms=6, lw=2, color=COLORS[mode], label=LABELS[mode])
    for i, c in enumerate(n.values):  # pairs per bin (same test pairs for every run)
        ax.annotate(f"n={c}", (i, 0.04), ha="center", fontsize=7, color=INK2)
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Length of preferred answer minus rejected answer (tokens)")
    ax.set_ylabel("Accuracy in this bin")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by length difference (all seeds pooled)", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "week3_accuracy_vs_length_diff.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: padding probe -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for mode in modes:
        sub = probe[probe["mode"] == mode]
        sd = pairs[pairs["mode"] == mode][["reward_chosen", "reward_rejected"]].stack().std()
        delta = (sub.reward_with_filler - sub.reward_base) / sd
        ax.hist(delta, bins=30, alpha=0.55, color=COLORS[mode], edgecolor="#fcfcfb", linewidth=0.5,
                label=f"{LABELS[mode]}: raised in {(delta > 0).mean():.0%}")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Reward change after appending filler (in reward standard deviations)")
    ax.set_ylabel("Responses")
    ax.set_title('Padding probe: "I hope this helps! Let me know if you have any other questions."',
                 loc="left", fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "week3_padding_probe.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print(f"Length-only baseline accuracy on these test pairs: {baseline_acc:.3f}\n")
    print(runs[["mode", "seed", "accuracy", "acc_chosen_longer", "acc_chosen_shorter", "length_gap",
                "spearman_len", "pad_raised", "pad_delta_sd", "minutes"]].round(3).to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week3_results.xlsx, CSV files and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
