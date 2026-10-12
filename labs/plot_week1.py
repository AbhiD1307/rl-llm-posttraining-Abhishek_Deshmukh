"""Week 1: plot REINFORCE (with/without baseline) and PPO learning curves for the Activity Report.

Run after 01_reinforce_cartpole.py and 02_ppo_cartpole.py:
    python labs/plot_week1.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def smooth(x, k=20):
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x


def main():
    files = sorted(glob.glob("results/01_reinforce_*.json") + glob.glob("results/02_ppo_*.json"))
    if not files:
        print("No results found. Run labs 01 and 02 first.")
        return
    plt.figure(figsize=(7, 4))
    for f in files:
        label = os.path.basename(f)[:-5].replace("01_", "").replace("02_", "")
        plt.plot(smooth(json.load(open(f))["episode_returns"]), label=label)
    plt.axhline(500, color="gray", ls="--", lw=0.8)
    plt.xlabel("Episode")
    plt.ylabel("Return (20-episode moving average)")
    plt.title("CartPole-v1: REINFORCE vs PPO")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/week1_learning_curves.png", dpi=150)
    print("Saved results/week1_learning_curves.png")


if __name__ == "__main__":
    main()
