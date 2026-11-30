"""Final code, part 1 of 4: RL foundations (Weeks 1-2) in one file.

Consolidates labs/week1/env.py, labs/week1-2/reinforce_cartpole.py and labs/week2/ppo_cartpole.py.
The algorithms and defaults are unchanged; only the entry point is shared. Subcommands:

  env         check that the required packages are installed (Week 1)
  reinforce   REINFORCE on CartPole, with or without a mean-return baseline (Weeks 1-2)
              --episodes 50 --lr 1e-2 reproduces the Week 1 runs; 500 episodes is the Week 2 lab
  ppo         PPO on CartPole (stable-baselines3) at a given clip range, with per-update diagnostics (Week 2)

Results are written as one JSON file per run, by default to result/week2/json/ (same file names as
Week 2), or to --out.

Usage:
    python labs/week8/rl_foundations.py env
    python labs/week8/rl_foundations.py reinforce --lr 1e-2 --seed 0 [--no-baseline] [--episodes 500]
    python labs/week8/rl_foundations.py ppo --clip-range 0.2 --seed 0
"""
import argparse
import importlib
import json
import os
import platform
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DEFAULT_OUT = os.path.join(ROOT, "result", "week2", "json")
PACKAGES = ["torch", "gymnasium", "numpy", "matplotlib", "pandas", "scipy", "openpyxl", "stable_baselines3"]


# ---- Environment check (Week 1) ----------------------------------------------------
def check_env(_args):
    print(f"Python {platform.python_version()} on {platform.platform()}")
    ok = True
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok]      {name} {getattr(mod, '__version__', '')}")
        except ImportError:
            print(f"  [MISSING] {name}")
            ok = False

    if ok:
        import gymnasium as gym
        import torch

        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=0)
        print(f"  CartPole reset ok, obs shape {obs.shape}")
        print(f"  torch device: {'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("Environment READY" if ok else "Environment NOT ready: pip install -r requirements.txt")
    sys.exit(0 if ok else 1)


# ---- REINFORCE (Weeks 1-2) ------------------------------------------------------------
def discounted_returns(rewards, gamma):
    returns, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        returns.append(g)
    return list(reversed(returns))


def run_reinforce(args):
    import gymnasium as gym
    import torch
    import torch.nn as nn

    class Policy(nn.Module):
        def __init__(self, obs_dim, n_actions, hidden=128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
            )

        def forward(self, x):
            return torch.distributions.Categorical(logits=self.net(x))

    torch.set_num_threads(1)  # many runs execute in parallel
    torch.manual_seed(args.seed)
    env = gym.make("CartPole-v1")
    policy = Policy(env.observation_space.shape[0], env.action_space.n)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    history, entropies = [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        log_probs, ents, rewards, done = [], [], [], False
        while not done:
            dist = policy(torch.as_tensor(obs, dtype=torch.float32))
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            ents.append(dist.entropy().item())
            obs, r, terminated, truncated, _ = env.step(action.item())
            rewards.append(r)
            done = terminated or truncated

        returns = torch.tensor(discounted_returns(rewards, args.gamma))
        if not args.no_baseline:
            # Mean-return baseline + normalization: same expected gradient, lower variance.
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = -(torch.stack(log_probs) * returns).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        history.append(sum(rewards))
        entropies.append(float(np.mean(ents)))

    os.makedirs(args.out, exist_ok=True)
    tag = "nobaseline" if args.no_baseline else "baseline"
    out = os.path.join(args.out, f"reinforce_{tag}_lr{args.lr:g}_seed{args.seed}.json")
    run_args = {k: v for k, v in vars(args).items() if k in ("episodes", "gamma", "lr", "no_baseline", "seed")}
    with open(out, "w") as f:
        json.dump({"episode_returns": history, "episode_entropy": entropies, "args": run_args}, f)
    print(f"Saved {os.path.relpath(out)}  last-50 avg return {np.mean(history[-50:]):.1f}")


# ---- PPO (Week 2) -------------------------------------------------------------------
def run_ppo(args):
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.monitor import Monitor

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

    torch.set_num_threads(1)  # many runs execute in parallel
    env = Monitor(gym.make("CartPole-v1"))
    model = PPO("MlpPolicy", env, clip_range=args.clip_range, seed=args.seed, verbose=0)
    stats = UpdateStats()
    model.learn(total_timesteps=args.timesteps, callback=stats)

    eval_env = Monitor(gym.make("CartPole-v1"))
    eval_env.reset(seed=10_000 + args.seed)
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"ppo_clip{args.clip_range:g}_seed{args.seed}.json")
    run_args = {k: v for k, v in vars(args).items() if k in ("timesteps", "clip_range", "seed")}
    with open(out, "w") as f:
        json.dump({
            "episode_returns": [float(r) for r in env.get_episode_rewards()],
            "eval_mean": float(mean_r), "eval_std": float(std_r),
            "updates": stats.rows, "args": run_args,
        }, f)
    print(f"Saved {os.path.relpath(out)}  eval {mean_r:.1f} +/- {std_r:.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="check the environment").set_defaults(func=check_env)

    r = sub.add_parser("reinforce", help="REINFORCE on CartPole")
    r.add_argument("--episodes", type=int, default=500)
    r.add_argument("--gamma", type=float, default=0.99)
    r.add_argument("--lr", type=float, default=1e-2)
    r.add_argument("--no-baseline", action="store_true")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=DEFAULT_OUT)
    r.set_defaults(func=run_reinforce)

    q = sub.add_parser("ppo", help="PPO on CartPole")
    q.add_argument("--timesteps", type=int, default=100_000)
    q.add_argument("--clip-range", type=float, default=0.2)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", default=DEFAULT_OUT)
    q.set_defaults(func=run_ppo)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
