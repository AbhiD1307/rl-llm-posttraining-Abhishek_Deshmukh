"""Week 5 lab: observe reward hacking with a deliberately flawed reward.

The reward pays for length and reasoning-sounding keywords, NOT correctness,
and the KL penalty is off (beta=0). Expect the training reward to climb while
test accuracy (measured separately) stays flat or drops. Read the saved samples
in results/06_reward_hacking.json and classify the hacking behaviors you see
(padding, repeated phrases, keyword stuffing, dropped final answer...).
These observations feed the taxonomy in the final paper.

Usage:
    python labs/06_reward_hacking.py --quick
    python labs/06_reward_hacking.py --reward length
"""
import argparse

from grpo_common import run_grpo
from rewards import keyword_reward, length_reward

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reward", choices=["length", "keyword", "both"], default="both")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    funcs = {"length": [length_reward], "keyword": [keyword_reward],
             "both": [length_reward, keyword_reward]}[a.reward]
    run_grpo(f"06_reward_hacking_{a.reward}", funcs, beta=0.0, quick=a.quick)
