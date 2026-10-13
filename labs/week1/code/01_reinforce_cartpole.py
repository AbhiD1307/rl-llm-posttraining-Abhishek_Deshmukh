"""Week 1 lab: REINFORCE (vanilla policy gradient) from scratch on CartPole.

Learning goals: policy, return, discounting, the policy-gradient estimator,
and why a baseline reduces variance.

Usage:
    python labs/week1/code/01_reinforce_cartpole.py --episodes 500
    python labs/week1/code/01_reinforce_cartpole.py --episodes 500 --no-baseline
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "result", "week1_result")


class Policy(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return torch.distributions.Categorical(logits=self.net(x))


def discounted_returns(rewards, gamma):
    returns, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        returns.append(g)
    return list(reversed(returns))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="50-episode smoke test")
    args = p.parse_args()
    if args.quick:
        args.episodes = 50

    torch.manual_seed(args.seed)
    env = gym.make("CartPole-v1")
    policy = Policy(env.observation_space.shape[0], env.action_space.n)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    history = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        log_probs, rewards, done = [], [], False
        while not done:
            dist = policy(torch.as_tensor(obs, dtype=torch.float32))
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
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
        if (ep + 1) % 25 == 0:
            print(f"episode {ep + 1:4d}  avg return (last 25): {np.mean(history[-25:]):.1f}")

    os.makedirs(RESULTS, exist_ok=True)
    tag = "nobaseline" if args.no_baseline else "baseline"
    out = os.path.join(RESULTS, f"01_reinforce_{tag}_seed{args.seed}.json")
    with open(out, "w") as f:
        json.dump({"episode_returns": history, "args": vars(args)}, f)
    print(f"Saved {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
