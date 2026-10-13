# Learning Document – Week 1

**Topic:** Kickoff and RL basics preview

## Key concepts
- **Policy** $\pi_\theta(a|s)$: the model that picks actions; for an LLM, the next-token distribution.
- **Return**: $G_t = \sum_{k\ge 0} \gamma^k r_{t+k}$, the discounted sum of future rewards.
- **Policy gradient**: $\nabla_\theta J = \mathbb{E}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\,(G_t - b)\right]$; a baseline $b$ lowers variance without changing the expected gradient.
- **Why it matters for LLMs**: post-training (RLHF, DPO, GRPO) optimizes a reward; a flawed reward leads to reward hacking (Goodhart's law).

## Readings
- Sutton & Barto, ch. 13: you can improve a policy directly by raising the probability of actions that led to high return (REINFORCE). The update is unbiased but noisy, so subtracting a baseline is the standard way to reduce variance.
- Amodei et al. (2016), *Concrete Problems in AI Safety*: "reward hacking" is one of five core safety problems. An agent maximizes the reward as written, not as intended, so bad reward design causes bad behavior.

## How this connects
Week 1 sets up the tools. With seed 0 alone, the baseline looked clearly better (83.0 vs 55.4 average return over episodes 26-50). Over 5 seeds the gap shrank to 67.9 vs 52.9 and was not significant (p = 0.71), and 2 of the 5 baseline runs collapsed below the random policy. Two lessons carry forward: (1) one run can mislead, so every later experiment reports several seeds; (2) policy-gradient updates can push a policy into a degenerate behavior, which is exactly what PPO clipping and the KL penalty in RLHF/GRPO are meant to prevent. Week 2 implements the full REINFORCE and PPO comparison. These methods are the base of all later methods and of the reward-hacking study.

## Reflection
Clear: the REINFORCE update and why a baseline helps in theory. Surprising: in practice, over 5 seeds, the baseline did not clearly help in 50 episodes, and it made some runs collapse. Theory says it lowers variance, but my measured variance across seeds went up. I think this comes from how the baseline is implemented (per-episode normalization) and the high learning rate, not from the idea itself. I will test this in Week 2.
Still unclear: how this maps to LLMs in detail. In LLMs the reward usually comes once at the end of a whole response, so it is unclear how credit is spread over the tokens, and how PPO's critic or GRPO's group baseline handles this. I will cover this in Weeks 2 and 5.

## Notes
- Setup: Python 3.13 virtual environment, torch 2.14, gymnasium 1.4, Apple Silicon (MPS). `labs/week1/code/00_check_env.py` confirms the setup.
- Smoke test: `python labs/week1/code/01_reinforce_cartpole.py --quick --seed N` for seeds 0-4, with and without `--no-baseline`. Re-running a seed gives exactly the same returns, so the results can be reproduced.
- `labs/week1/code/analyze_week1.py` turns the runs into `result/week1_result/week1_results.xlsx`, a CSV, and a learning-curve plot.
- Measured random policy: 23.7 average return (100 episodes). 8 of 10 REINFORCE runs beat it by episode 50.
- Collapsed runs score about 9-10: the return of always pushing the cart the same way. A return *below* random is a useful sign that something degenerate happened.
- Normalizing returns (subtract the mean, divide by the std) acts as the baseline here. It is simple, but with lr 1e-2 it also made 2 of 5 runs collapse.
- The later labs (reward model, DPO, GRPO) need a GPU. Plan: free Google Colab (T4) with ~0.5B-parameter models.
- Every experiment uses only public data. No iCare data, and nothing shared with the CSS 601 thesis.
