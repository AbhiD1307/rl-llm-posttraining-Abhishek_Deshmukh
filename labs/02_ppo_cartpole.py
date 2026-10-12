"""Week 1 lab (part 2): PPO on CartPole with stable-baselines3.

Learning goals: clipped surrogate objective, advantage estimation (GAE),
entropy bonus, and how PPO compares to plain REINFORCE in sample efficiency.
Try changing --clip-range (0.1 / 0.2 / 0.4) and note the effect in your report.

Usage:
    python labs/02_ppo_cartpole.py --timesteps 50000
"""
import argparse
import json
import os

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=50_000)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="5k-step smoke test")
    args = p.parse_args()
    if args.quick:
        args.timesteps = 5_000

    env = Monitor(gym.make("CartPole-v1"))
    model = PPO(
        "MlpPolicy", env, clip_range=args.clip_range, ent_coef=args.ent_coef,
        seed=args.seed, verbose=1,
    )
    model.learn(total_timesteps=args.timesteps)

    mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=20)
    print(f"Eval return: {mean_r:.1f} +/- {std_r:.1f}")

    os.makedirs("results", exist_ok=True)
    out = f"results/02_ppo_clip{args.clip_range}.json"
    with open(out, "w") as f:
        json.dump({
            "eval_mean": mean_r, "eval_std": std_r,
            "episode_returns": [float(r) for r in env.get_episode_rewards()],
            "args": vars(args),
        }, f)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
