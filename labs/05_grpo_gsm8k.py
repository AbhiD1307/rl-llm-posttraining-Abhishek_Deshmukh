"""Week 4 lab: GRPO on GSM8K with a verifiable correctness reward.

Learning goals: group-relative advantages (no value network), verifiable
rewards, and the KL coefficient beta. This run is the baseline that the
reward-hacking (Week 5) and mitigation (Week 6) labs compare against.

Usage:
    python labs/05_grpo_gsm8k.py --quick
    python labs/05_grpo_gsm8k.py
"""
import argparse

from grpo_common import run_grpo
from rewards import correctness_reward, format_reward

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    run_grpo("05_grpo_baseline", [correctness_reward, format_reward], beta=a.beta, quick=a.quick)
