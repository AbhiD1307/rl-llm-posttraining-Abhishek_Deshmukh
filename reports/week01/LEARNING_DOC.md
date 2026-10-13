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
Week 1 sets up the tools. The CartPole smoke test already shows the baseline effect in practice: average return was 83.0 with a baseline vs 55.4 without, over the last 25 of 50 episodes. Week 2 implements the full REINFORCE and PPO comparison. These methods are the base of all later methods and of the reward-hacking study.

## Reflection
Clear: the REINFORCE update and why a baseline helps. The code is short, and the effect shows up even in a 50-episode run.
Still unclear: how this maps to LLMs in detail. In LLMs the reward usually comes once at the end of a whole response, so it is unclear how credit is spread over the tokens, and how PPO's critic or GRPO's group baseline handles this. I will cover this in Weeks 2 and 5.
