"""Week 6 lab: mitigate the Week 5 reward hacking and compare.

Two mitigations, which you can test separately or together:
  --mitigation kl      same flawed reward, but KL penalty on (beta > 0)
  --mitigation reward  correctness reward + length and repetition penalties
  --mitigation both    robust reward + KL penalty
Compare test accuracy and average length in results/ against
results/06_reward_hacking_*.json and results/05_grpo_baseline.json.

Usage:
    python labs/07_mitigation.py --quick
    python labs/07_mitigation.py --mitigation kl --beta 0.1
"""
import argparse

from grpo_common import run_grpo
from rewards import (correctness_reward, format_reward, keyword_reward,
                     length_penalty, length_reward, repetition_penalty)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mitigation", choices=["kl", "reward", "both"], default="both")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()

    if a.mitigation == "kl":
        funcs, beta = [length_reward, keyword_reward], a.beta
    else:
        funcs = [correctness_reward, format_reward, length_penalty, repetition_penalty]
        beta = a.beta if a.mitigation == "both" else 0.0
    run_grpo(f"07_mitigation_{a.mitigation}", funcs, beta=beta, quick=a.quick)
