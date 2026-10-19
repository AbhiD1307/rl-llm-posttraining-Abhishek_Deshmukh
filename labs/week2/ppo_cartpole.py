"""Week 2 lab: PPO on CartPole (stable-baselines3) at three clip ranges.

Learning goals: the clipped surrogate objective, advantage estimation (GAE),
and how clipping limits each policy update. Besides episode returns, the run
logs PPO's own diagnostics after every update: clip fraction (share of samples
where clipping was active), approximate KL to the previous policy, and entropy.

Usage:
    python labs/week2/ppo_cartpole.py --clip-range 0.2 --seed 0
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week2", "json")


class UpdateStats(BaseCallback):
    """Records PPO's training diagnostics from the previous update."""

    KEYS = {"train/clip_fraction": "clip_fraction", "train/approx_kl": "approx_kl",
            "train/entropy_loss": "entropy_loss"}

    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        vals = self.model.logger.name_to_value
        if "train/clip_fraction" in vals:
            row = {"timesteps": self.num_timesteps}
            row.update({short: float(vals[k]) for k, short in self.KEYS.items()})
            row["entropy"] = -row.pop("entropy_loss")
            self.rows.append(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_num_threads(1)  # many runs execute in parallel
    env = Monitor(gym.make("CartPole-v1"))
    model = PPO("MlpPolicy", env, clip_range=args.clip_range, seed=args.seed, verbose=0)
    stats = UpdateStats()
    model.learn(total_timesteps=args.timesteps, callback=stats)

    eval_env = Monitor(gym.make("CartPole-v1"))
    eval_env.reset(seed=10_000 + args.seed)
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ppo_clip{args.clip_range:g}_seed{args.seed}.json")
    with open(out, "w") as f:
        json.dump({
            "episode_returns": [float(r) for r in env.get_episode_rewards()],
            "eval_mean": float(mean_r), "eval_std": float(std_r),
            "updates": stats.rows, "args": vars(args),
        }, f)
    print(f"Saved {os.path.relpath(out)}  eval {mean_r:.1f} +/- {std_r:.1f}")


if __name__ == "__main__":
    main()
