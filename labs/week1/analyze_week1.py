"""Week 1: analyze the REINFORCE smoke tests across seeds.

Measures a random-policy reference, summarizes every run, tests whether the
baseline helps (paired over seeds), and writes an Excel workbook, a CSV and a
learning-curve plot for the Kickoff Report.

Usage (after running reinforce_cartpole.py for each seed and variant):
    python labs/week1/analyze_week1.py
"""

import glob
import json
import os
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEEK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week1")
JSON_DIR = os.path.join(WEEK, "json")      # raw runs (input)
RESULTS = os.path.join(WEEK, "xlsx_png")   # Excel, CSV and plots (output)
THRESHOLD = 100  # "clearly learning": well above the random policy
COLORS = {"baseline": "#2a78d6", "nobaseline": "#eb6834"}
LABELS = {"baseline": "With baseline", "nobaseline": "No baseline"}


def random_policy_returns(n=100, seed=0):
    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    out = []
    for ep in range(n):
        env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            _, r, terminated, truncated, _ = env.step(env.action_space.sample())
            total += r
            done = terminated or truncated
        out.append(total)
    return out


def load_runs():
    runs = []
    for path in sorted(glob.glob(os.path.join(JSON_DIR, "01_reinforce_*_seed*.json"))):
        d = json.load(open(path))
        variant = "nobaseline" if d["args"]["no_baseline"] else "baseline"
        runs.append({"variant": variant, "seed": d["args"]["seed"],
                     "returns": d["episode_returns"]})
    return runs


def summarize_run(r):
    x = np.asarray(r["returns"])
    half = len(x) // 2
    hit = np.nonzero(x >= THRESHOLD)[0]
    return {
        "variant": LABELS[r["variant"]], "seed": r["seed"], "episodes": len(x),
        "avg_first_half": x[:half].mean(), "avg_second_half": x[half:].mean(),
        "improvement": x[half:].mean() - x[:half].mean(),
        "avg_last_10": x[-10:].mean(), "best_episode": x.max(),
        f"first_episode_>={THRESHOLD}": int(hit[0]) + 1 if len(hit) else None,
    }


def main():
    runs = load_runs()
    if not runs:
        print("No results found. Run labs/week1/reinforce_cartpole.py first.")
        return

    rand = random_policy_returns()
    per_run = pd.DataFrame([summarize_run(r) for r in runs])

    summary = per_run.groupby("variant").agg(
        seeds=("seed", "count"),
        avg_first_half=("avg_first_half", "mean"),
        avg_second_half=("avg_second_half", "mean"),
        std_second_half=("avg_second_half", "std"),
        avg_last_10=("avg_last_10", "mean"),
        best_episode=("best_episode", "max"),
    ).round(1).reset_index()
    summary.loc[len(summary)] = ["Random policy (100 eps)", np.nan, np.nan,
                                 round(np.mean(rand), 1), round(np.std(rand, ddof=1), 1),
                                 np.nan, max(rand)]

    # Paired comparison: same seed, with vs without baseline (second-half average).
    pivot = per_run.pivot(index="seed", columns="variant", values="avg_second_half").dropna()
    b, nb = pivot[LABELS["baseline"]], pivot[LABELS["nobaseline"]]
    t, p = stats.ttest_rel(b, nb) if len(pivot) > 1 else (np.nan, np.nan)
    test = pd.DataFrame([
        ["Seeds compared", len(pivot)],
        ["Seeds where baseline is better", int((b > nb).sum())],
        ["Mean difference (baseline - no baseline)", round((b - nb).mean(), 1)],
        ["Paired t statistic", round(t, 2)],
        ["p-value (two-sided)", round(p, 4)],
        ["Random policy mean return", round(np.mean(rand), 1)],
    ], columns=["metric", "value"])

    episodes = pd.DataFrame({f"{r['variant']}_seed{r['seed']}": r["returns"] for r in runs})
    episodes.index = episodes.index + 1
    episodes.index.name = "episode"

    os.makedirs(RESULTS, exist_ok=True)
    with pd.ExcelWriter(os.path.join(RESULTS, "week1_results.xlsx")) as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        test.to_excel(xl, sheet_name="Baseline test", index=False)
        per_run.round(1).to_excel(xl, sheet_name="Per run", index=False)
        episodes.to_excel(xl, sheet_name="Episode returns")
        pd.DataFrame({"episode": range(1, len(rand) + 1), "return": rand}).to_excel(
            xl, sheet_name="Random policy", index=False)
    episodes.to_csv(os.path.join(RESULTS, "week1_episode_returns.csv"))

    # Learning curves: mean over seeds, band = min to max over seeds.
    fig, ax = plt.subplots(figsize=(7, 4))
    for variant in ("baseline", "nobaseline"):
        cols = [c for c in episodes if c.startswith(variant + "_")]
        m = episodes[cols].rolling(5, min_periods=1).mean()
        ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color=COLORS[variant],
                        alpha=0.15, linewidth=0)
        ax.plot(m.index, m.mean(axis=1), color=COLORS[variant], lw=2,
                label=f"{LABELS[variant]} (mean of {len(cols)} seeds)")
        ax.annotate(LABELS[variant], (m.index[-1], m.mean(axis=1).iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    color="#0b0b0b", fontsize=9)
    ax.axhline(np.mean(rand), color="#52514e", ls="--", lw=1)
    ax.annotate(f"Random policy ({np.mean(rand):.0f})", (1, np.mean(rand)),
                xytext=(0, 4), textcoords="offset points", color="#52514e", fontsize=9)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (5-episode moving average)")
    ax.set_title("REINFORCE on CartPole-v1: with vs without baseline", loc="left")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(1, len(episodes) + 12)
    fig.text(0.01, 0.01, "Line = mean over seeds; shaded band = min to max over seeds.",
             color="#52514e", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week1_learning_curves.png"), dpi=150)

    print(summary.to_string(index=False))
    print()
    print(test.to_string(index=False))
    print(f"\nSaved week1_results.xlsx, week1_episode_returns.csv and "
          f"week1_learning_curves.png to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
