# Learning Document – Week 2

**Topic:** RL foundations, policy gradients, and PPO

## Key concepts
- **Policy gradient (REINFORCE):** raise the log-probability of actions in proportion to the return that followed them: $\nabla_\theta J = \mathbb{E}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\,(G_t - b)\right]$. Unbiased, but the variance is high, because a whole episode's return is credited to every action in it.
- **Baseline and advantage:** subtracting a baseline $b$ does not change the expected gradient but can lower its variance. The *advantage* $A_t = G_t - V(s_t)$ asks "was this action better than usual from this state?" PPO learns $V$ with a critic network; GRPO (Week 5) instead uses the average reward of a group of sampled answers.
- **Entropy:** $H(\pi) = -\sum_a \pi(a|s)\log\pi(a|s)$. For two actions it ranges from $\ln 2 \approx 0.693$ (random) to $0$ (always the same action). Low entropy is fine if the chosen action is good, and a failure if it is not: then the agent stops exploring and cannot recover.
- **Why large updates are dangerous:** a policy-gradient step is computed from data collected by the *old* policy. A big step can move the policy to a region where that data no longer describes it, and the next batch of data then comes from a worse policy.
- **PPO's clipped objective:** with probability ratio $r_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_{old}}(a_t|s_t)$, PPO maximizes $\mathbb{E}\left[\min\left(r_t A_t,\ \mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)\,A_t\right)\right]$. Once the ratio leaves $[1-\epsilon, 1+\epsilon]$ in the helpful direction, the gradient for that sample becomes zero, so one batch cannot push the policy too far. $\epsilon$ is the clip range (0.1 / 0.2 / 0.4 in this week's lab).
- **GAE:** Generalized Advantage Estimation mixes one-step and multi-step return estimates with a parameter $\lambda$, trading bias for variance.
- **Diagnostics PPO exposes:** *clip fraction* (share of samples where clipping was active) and *approximate KL* between the old and new policy. Both measure how far each update moved the policy.

## Readings
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*: PPO keeps the stability of trust-region methods (TRPO) with a much simpler first-order objective, by clipping the probability ratio instead of solving a constrained problem. It reuses each batch for several epochs, which plain REINFORCE cannot do safely.
- Sutton & Barto, ch. 13 (revisited): the baseline result holds *in expectation*. Nothing guarantees it helps for a particular implementation, learning rate or number of episodes. This week's experiment checks that in practice.

## How this connects to LLM post-training
In RLHF, the "action" is a token and the "episode" is a whole response, with one reward at the end. PPO-based RLHF (Ouyang et al., 2022) adds a KL penalty to a frozen reference model on top of clipping. Both have the same purpose as the clip range here: stop the policy from moving too fast toward whatever the reward currently favors. In this study that matters because moving too fast toward a flawed reward is exactly how reward hacking appears (Weeks 6-7).

## Reflection
The biggest surprise was how much the learning rate mattered compared with the baseline. In Week 1 I expected the baseline to be the main factor, but at lr 1e-2 runs with identical settings ended anywhere from 9 to 500, and the baseline made no measurable difference. Only at lr 1e-3, where updates were small enough to be stable, did the baseline clearly help (p = 0.037). My Week 1 explanation of the collapse mostly held up: logging entropy showed the collapsed runs had become fully deterministic, and none collapsed at the lower learning rate. I was wrong, though, to assume a collapse is permanent, because one run that looked collapsed at episode 50 recovered later. PPO made the idea of "limiting the step size" concrete for me: a wider clip range produced about 11x larger policy changes per update, and every PPO run stayed solved. What I still do not fully understand is how this maps to LLMs, where one reward is shared by hundreds of tokens. I want to see in Week 5 whether a sudden drop in token entropy during GRPO is an early warning of reward hacking, the same way it signalled collapse here.
