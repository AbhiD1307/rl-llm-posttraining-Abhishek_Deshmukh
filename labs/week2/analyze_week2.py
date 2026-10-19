"""Week 2: analyze the full REINFORCE runs and the PPO runs.

Definitions (fixed before looking at results):
  solved     the 20-episode moving average return reaches 475 (CartPole-v1 threshold)
  collapsed  average return over the last 50 episodes is below the random policy
  ended_solved  average return over the last 20 episodes is at least 475
  entropy    mean policy entropy per episode; ln 2 = 0.693 is fully random,
             0 is deterministic

Writes result/week2/week2_results.xlsx, the same tables as CSV files, and three plots.

Usage (after running reinforce_cartpole.py and ppo_cartpole.py):
    python labs/week2/analyze_week2.py
"""
import glob
import json
import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEEK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week2")
JSON_DIR = os.path.join(WEEK, "json")      # raw runs (input)
RESULTS = os.path.join(WEEK, "xlsx_png")   # Excel, CSV and plots (output)
SOLVED = 475
WINDOW = 20
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUES = ["#7fb0ee", "#2a78d6", "#0d3d7a"]  # clip 0.1 / 0.2 / 0.4, light to dark
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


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


def moving_avg(x, k=WINDOW):
    return pd.Series(x).rolling(k, min_periods=1).mean().to_numpy()


def solve_point(returns):
    """(episode, env steps) at which the moving average first reaches SOLVED, else (None, None)."""
    ma = moving_avg(returns)
    hit = np.nonzero(ma >= SOLVED)[0]
    if not len(hit):
        return None, None
    i = int(hit[0])
    return i + 1, int(np.sum(returns[: i + 1]))  # CartPole: return = steps in the episode


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(JSON_DIR, pattern)))]


def main():
    rand = random_policy_returns()
    rand_mean = float(np.mean(rand))

    # ---- REINFORCE -----------------------------------------------------------
    rf_rows, rf_returns, rf_entropy = [], {}, {}
    for d in load("reinforce_*_seed*.json"):
        a, x = d["args"], np.asarray(d["episode_returns"])
        variant = "No baseline" if a["no_baseline"] else "With baseline"
        name = f"{'nobaseline' if a['no_baseline'] else 'baseline'}_lr{a['lr']:g}_seed{a['seed']}"
        ep, steps = solve_point(x)
        ent = np.asarray(d["episode_entropy"])
        rf_rows.append({
            "variant": variant, "lr": a["lr"], "seed": a["seed"],
            "avg_last_50": x[-50:].mean(), "best_episode": x.max(),
            "solved": ep is not None, "episodes_to_solve": ep, "steps_to_solve": steps,
            "ended_solved": x[-WINDOW:].mean() >= SOLVED,
            "collapsed": x[-50:].mean() < rand_mean,
            "entropy_last_50": ent[-50:].mean(), "total_steps": int(x.sum()),
        })
        rf_returns[name], rf_entropy[name] = x, ent
    rf = pd.DataFrame(rf_rows)
    if rf.empty:
        print("No REINFORCE results found. Run labs/week2/reinforce_cartpole.py first.")
        return

    # ---- PPO -----------------------------------------------------------------
    ppo_rows, ppo_eps, ppo_upd = [], [], []
    for d in load("ppo_clip*_seed*.json"):
        a, x = d["args"], np.asarray(d["episode_returns"])
        ep, steps = solve_point(x)
        u = pd.DataFrame(d["updates"])
        ppo_rows.append({
            "clip_range": a["clip_range"], "seed": a["seed"], "episodes": len(x),
            "avg_last_50": x[-50:].mean(), "eval_mean_20": d["eval_mean"],
            "solved": ep is not None, "episodes_to_solve": ep, "steps_to_solve": steps,
            "ended_solved": x[-WINDOW:].mean() >= SOLVED,
            "collapsed": x[-50:].mean() < rand_mean,
            "mean_clip_fraction": u["clip_fraction"].mean(),
            "mean_approx_kl": u["approx_kl"].mean(),
            "max_approx_kl": u["approx_kl"].max(),
            "entropy_final": u["entropy"].iloc[-1],
        })
        cum = np.cumsum(x)
        ppo_eps += [{"clip_range": a["clip_range"], "seed": a["seed"], "episode": i + 1,
                     "return": r, "cumulative_steps": int(c)} for i, (r, c) in enumerate(zip(x, cum))]
        ppo_upd += [{"clip_range": a["clip_range"], "seed": a["seed"], **row} for row in d["updates"]]
    ppo = pd.DataFrame(ppo_rows)

    # ---- Summary tables ------------------------------------------------------
    def summarize(df, keys):
        g = df.groupby(keys)
        out = g.agg(runs=("seed", "count"),
                    avg_last_50=("avg_last_50", "mean"), std_last_50=("avg_last_50", "std"),
                    solved=("solved", "sum"), ended_solved=("ended_solved", "sum"),
                    collapsed=("collapsed", "sum"),
                    median_steps_to_solve=("steps_to_solve", "median")).reset_index()
        return out

    rf_sum = summarize(rf, ["variant", "lr"])
    rf_sum.insert(0, "method", "REINFORCE")
    rf_sum = rf_sum.merge(rf.groupby(["variant", "lr"])["entropy_last_50"].mean().reset_index(),
                          on=["variant", "lr"])
    ppo_sum = summarize(ppo, ["clip_range"])
    ppo_sum.insert(0, "method", "PPO")
    ppo_sum = ppo_sum.merge(ppo.groupby("clip_range")[["mean_clip_fraction", "mean_approx_kl",
                                                        "eval_mean_20"]].mean().reset_index(),
                            on="clip_range")
    summary = pd.concat([rf_sum, ppo_sum], ignore_index=True)
    summary.loc[len(summary), ["method", "avg_last_50", "std_last_50"]] = [
        "Random policy (100 eps)", rand_mean, np.std(rand, ddof=1)]
    summary = summary.round(4)

    # ---- Tests ---------------------------------------------------------------
    tests = []
    for lr in sorted(rf["lr"].unique(), reverse=True):
        pv = rf[rf.lr == lr].pivot(index="seed", columns="variant", values="avg_last_50")
        b, nb = pv["With baseline"], pv["No baseline"]
        t, pval = stats.ttest_rel(b, nb)
        tests.append({"test": f"Baseline vs no baseline, lr {lr:g} (paired t over seeds, last-50 avg)",
                      "n": len(pv), "effect": f"mean diff {(b - nb).mean():+.1f}; baseline better in {(b > nb).sum()}/{len(pv)}",
                      "statistic": round(t, 3), "p_value": round(pval, 4)})
    for variant in ("With baseline", "No baseline"):
        sub = rf[rf.variant == variant]
        hi, lo = sub[sub.lr == 1e-2], sub[sub.lr == 1e-3]
        table = [[hi.collapsed.sum(), (~hi.collapsed).sum()], [lo.collapsed.sum(), (~lo.collapsed).sum()]]
        _, pval = stats.fisher_exact(table)
        tests.append({"test": f"Collapse rate, lr 1e-2 vs 1e-3, {variant.lower()} (Fisher exact)",
                      "n": len(sub), "effect": f"{hi.collapsed.sum()}/{len(hi)} vs {lo.collapsed.sum()}/{len(lo)} collapsed",
                      "statistic": np.nan, "p_value": round(pval, 4)})
    rf_all = rf
    ppo_all = ppo
    table = [[rf_all.collapsed.sum(), (~rf_all.collapsed).sum()],
             [ppo_all.collapsed.sum(), (~ppo_all.collapsed).sum()]]
    _, pval = stats.fisher_exact(table)
    tests.append({"test": "Collapse rate, all REINFORCE vs all PPO runs (Fisher exact)",
                  "n": len(rf_all) + len(ppo_all),
                  "effect": f"{rf_all.collapsed.sum()}/{len(rf_all)} vs {ppo_all.collapsed.sum()}/{len(ppo_all)} collapsed",
                  "statistic": np.nan, "p_value": round(pval, 4)})
    table = [[rf_all.solved.sum(), (~rf_all.solved).sum()], [ppo_all.solved.sum(), (~ppo_all.solved).sum()]]
    _, pval = stats.fisher_exact(table)
    tests.append({"test": "Solved rate, all REINFORCE vs all PPO runs (Fisher exact)",
                  "n": len(rf_all) + len(ppo_all),
                  "effect": f"{rf_all.solved.sum()}/{len(rf_all)} vs {ppo_all.solved.sum()}/{len(ppo_all)} solved",
                  "statistic": np.nan, "p_value": round(pval, 6)})
    # Every PPO run ends at 500, so compare how fast each clip range solves the task.
    groups = [ppo[ppo.clip_range == c]["steps_to_solve"].dropna() for c in sorted(ppo.clip_range.unique())]
    h, pval = stats.kruskal(*groups)
    tests.append({"test": "PPO clip range 0.1 / 0.2 / 0.4: env steps to solve (Kruskal-Wallis)",
                  "n": sum(len(g) for g in groups),
                  "effect": "medians " + " / ".join(f"{g.median():.0f}" for g in groups),
                  "statistic": round(h, 3), "p_value": round(pval, 4)})
    tests = pd.DataFrame(tests)

    # ---- Excel ---------------------------------------------------------------
    rf_ret = pd.DataFrame(rf_returns)
    rf_ret.index = rf_ret.index + 1
    rf_ret.index.name = "episode"
    rf_ent = pd.DataFrame(rf_entropy)
    rf_ent.index = rf_ent.index + 1
    rf_ent.index.name = "episode"
    os.makedirs(RESULTS, exist_ok=True)
    with pd.ExcelWriter(os.path.join(RESULTS, "week2_results.xlsx")) as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        tests.to_excel(xl, sheet_name="Tests", index=False)
        rf.round(3).to_excel(xl, sheet_name="REINFORCE runs", index=False)
        ppo.round(4).to_excel(xl, sheet_name="PPO runs", index=False)
        rf_ret.to_excel(xl, sheet_name="REINFORCE returns")
        rf_ent.round(4).to_excel(xl, sheet_name="REINFORCE entropy")
        pd.DataFrame(ppo_eps).to_excel(xl, sheet_name="PPO returns", index=False)
        pd.DataFrame(ppo_upd).round(5).to_excel(xl, sheet_name="PPO updates", index=False)
        pd.DataFrame({"episode": range(1, len(rand) + 1), "return": rand}).to_excel(
            xl, sheet_name="Random policy", index=False)

    # Same data as CSV, for tools other than Excel.
    summary.to_csv(os.path.join(RESULTS, "week2_summary.csv"), index=False)
    tests.to_csv(os.path.join(RESULTS, "week2_tests.csv"), index=False)
    rf.round(3).to_csv(os.path.join(RESULTS, "week2_reinforce_runs.csv"), index=False)
    ppo.round(4).to_csv(os.path.join(RESULTS, "week2_ppo_runs.csv"), index=False)
    rf_ret.to_csv(os.path.join(RESULTS, "week2_reinforce_episode_returns.csv"))
    rf_ent.round(4).to_csv(os.path.join(RESULTS, "week2_reinforce_episode_entropy.csv"))
    pd.DataFrame(ppo_eps).to_csv(os.path.join(RESULTS, "week2_ppo_episode_returns.csv"), index=False)
    pd.DataFrame(ppo_upd).round(5).to_csv(os.path.join(RESULTS, "week2_ppo_updates.csv"), index=False)

    # ---- Plot 1: REINFORCE learning curves, one panel per learning rate --------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, lr in zip(axes, (1e-2, 1e-3)):
        for tag, label, color in (("baseline", "With baseline", BLUE), ("nobaseline", "No baseline", ORANGE)):
            cols = [c for c in rf_ret if c.startswith(f"{tag}_lr{lr:g}_")]
            m = rf_ret[cols].apply(moving_avg)
            ax.fill_between(m.index, m.quantile(0.25, axis=1), m.quantile(0.75, axis=1),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(m.index, m.median(axis=1), color=color, lw=2, label=f"{label} (median of {len(cols)})")
        ax.axhline(rand_mean, color=INK2, ls="--", lw=1)
        ax.axhline(SOLVED, color=INK2, ls=":", lw=1)
        ax.set_title(f"Learning rate {lr:g}", loc="left", fontsize=11)
        ax.set_xlabel("Episode")
        style(ax)
    axes[0].set_ylabel(f"Return ({WINDOW}-episode moving average)")
    axes[1].annotate(f"random policy ({rand_mean:.0f})", (500, rand_mean), xytext=(0, 4),
                     textcoords="offset points", color=INK2, fontsize=8, ha="right")
    axes[1].annotate(f"solved ({SOLVED})", (500, SOLVED), xytext=(0, 4),
                     textcoords="offset points", color=INK2, fontsize=8, ha="right")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.88))
    fig.suptitle("REINFORCE on CartPole-v1, 10 seeds per setting", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "Line = median over seeds; shaded band = 25th to 75th percentile.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(os.path.join(RESULTS, "week2_reinforce_curves.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: entropy vs final return (collapse check) ---------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for variant, color in (("With baseline", BLUE), ("No baseline", ORANGE)):
        for lr, marker in ((1e-2, "o"), (1e-3, "s")):
            s = rf[(rf.variant == variant) & (rf.lr == lr)]
            ax.scatter(s.entropy_last_50, s.avg_last_50, s=46, marker=marker, color=color,
                       edgecolor="#fcfcfb", linewidth=1.5, label=f"{variant}, lr {lr:g}", zorder=3)
    ax.axhline(rand_mean, color=INK2, ls="--", lw=1)
    ax.annotate(f"random policy ({rand_mean:.0f})", (0.69, rand_mean), xytext=(0, 4),
                textcoords="offset points", color=INK2, fontsize=8, ha="right")
    ax.axvline(np.log(2), color=INK2, ls=":", lw=1)
    ax.annotate("fully random\n(ln 2)", (np.log(2), 480), xytext=(-4, 0), textcoords="offset points",
                color=INK2, fontsize=8, ha="right", va="top")
    ax.set_xlim(-0.02, 0.72)
    ax.set_xlabel("Policy entropy, last 50 episodes (0 = always the same action)")
    ax.set_ylabel("Average return, last 50 episodes")
    ax.set_title("REINFORCE: entropy vs final return (one point per run)", loc="left", fontsize=11)
    style(ax)
    n_col = int(rf.collapsed.sum())
    if n_col:
        c = rf[rf.collapsed]
        ax.annotate(f"{n_col} collapsed runs overlap here\n(entropy {c.entropy_last_50.mean():.2f}, return {c.avg_last_50.mean():.0f})",
                    (c.entropy_last_50.mean(), c.avg_last_50.mean()), xytext=(14, 30),
                    textcoords="offset points", fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "week2_entropy_vs_return.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: REINFORCE vs PPO on the same x-axis (environment steps) ------
    grid = np.arange(0, 100_001, 1000)

    def on_grid(returns):
        cum = np.cumsum(returns)
        y = np.interp(grid, cum, moving_avg(returns), left=np.nan, right=np.nan)
        y[grid > cum[-1]] = np.nan
        return y

    fig, ax = plt.subplots(figsize=(7, 4))
    best = rf_sum.sort_values("avg_last_50", ascending=False).iloc[0]
    tag = "nobaseline" if best.variant == "No baseline" else "baseline"
    cols = [c for c in rf_ret if c.startswith(f"{tag}_lr{best.lr:g}_")]
    curves = np.vstack([on_grid(rf_ret[c].dropna().to_numpy()) for c in cols])
    ax.plot(grid, np.nanmedian(curves, axis=0), color=ORANGE, lw=2,
            label=f"REINFORCE, best setting ({best.variant.lower()}, lr {best.lr:g})")
    pe = pd.DataFrame(ppo_eps)
    for c, color in zip(sorted(pe.clip_range.unique()), BLUES):
        curves = np.vstack([on_grid(g["return"].to_numpy()) for _, g in pe[pe.clip_range == c].groupby("seed")])
        ax.plot(grid, np.nanmedian(curves, axis=0), color=color, lw=2, label=f"PPO, clip {c:g}")
    ax.axhline(SOLVED, color=INK2, ls=":", lw=1)
    ax.annotate(f"solved ({SOLVED})", (100_000, SOLVED), xytext=(0, -11), textcoords="offset points",
                color=INK2, fontsize=8, ha="right")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(f"Return ({WINDOW}-episode moving average)")
    ax.set_title("Same budget of environment steps: REINFORCE vs PPO", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "Lines = median over 10 seeds.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RESULTS, "week2_reinforce_vs_ppo.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print(f"\nSaved week2_results.xlsx and 3 plots to {os.path.relpath(RESULTS)}")


if __name__ == "__main__":
    main()
