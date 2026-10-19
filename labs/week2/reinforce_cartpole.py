"""Week 2 lab: full REINFORCE on CartPole, with and without a baseline, at two learning rates.

Same algorithm as Week 1 (labs/week1/reinforce_cartpole.py), run for 500 episodes.
It also logs the policy's entropy each episode, to test directly whether the
Week 1 "collapsed" runs had become deterministic (entropy near 0).

Usage:
    python labs/week2/reinforce_cartpole.py --lr 1e-2 --seed 0
    python labs/week2/reinforce_cartpole.py --lr 1e-3 --seed 0 --no-baseline
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week2", "json")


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
    args = p.parse_args()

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
            # Mean-return baseline + normalization (identical to Week 1).
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = -(torch.stack(log_probs) * returns).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        history.append(sum(rewards))
        entropies.append(float(np.mean(ents)))

    os.makedirs(RESULTS, exist_ok=True)
    tag = "nobaseline" if args.no_baseline else "baseline"
    out = os.path.join(RESULTS, f"reinforce_{tag}_lr{args.lr:g}_seed{args.seed}.json")
    with open(out, "w") as f:
        json.dump({"episode_returns": history, "episode_entropy": entropies, "args": vars(args)}, f)
    print(f"Saved {os.path.relpath(out)}  last-50 avg return {np.mean(history[-50:]):.1f}")


if __name__ == "__main__":
    main()
