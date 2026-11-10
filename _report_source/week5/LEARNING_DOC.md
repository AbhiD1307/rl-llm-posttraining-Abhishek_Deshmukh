# Learning Document – Week 5

**Topic:** GRPO and verifiable rewards

## Key concepts
- **Why a new algorithm for LLMs:** PPO needs a value network (critic) about as large as the policy, to estimate how good each state is. For language models that doubles memory, and the value of a half-written answer is hard to learn.
- **GRPO (Group Relative Policy Optimization):** for each question, sample a *group* of $G$ answers, score them, and use the reward relative to the group as the advantage: $A_i = \frac{r_i - \mathrm{mean}(r_{1..G})}{\mathrm{std}(r_{1..G})}$. The group average plays the role of the baseline from Week 1. No critic is needed.
- **The GRPO loss:** PPO's clipped objective with these group advantages, applied to every token of the answer, plus a KL penalty to the reference model added directly to the loss. With one gradient step per batch (as in my lab), the probability ratio is 1 and the loss reduces to REINFORCE with a group baseline plus a KL penalty.
- **The k3 KL estimator:** per token, $\frac{\pi_{ref}}{\pi} - \log\frac{\pi_{ref}}{\pi} - 1$. It is always non-negative and only needs the log-probability of the sampled token, not the full distribution.
- **The zero-variance problem:** if all $G$ answers to a question get the same reward (all wrong or all right), every advantage is 0 and that question teaches nothing. For a weak model on hard problems, most groups give no signal. This is why the group size and the difficulty of the questions matter.
- **Verifiable rewards:** when the answer can be checked by a rule (a number in GSM8K, a passing unit test in code), the reward is a program, not a learned model. That removes reward-model error, the Week 3 failure mode, but not misspecification. If the rule checks the wrong thing (for example, only the format), the policy will optimize the wrong thing.
- **Format rewards:** a small bonus for a parseable answer (here `\boxed{}`). It helps a weak model get *any* signal early on, but it is also the simplest reward to hack: the model can learn the format without learning the math.

## Readings
- Shao et al. (2024), *DeepSeekMath*: introduces GRPO and shows it improves math reasoning with less memory than PPO; they also find RL mainly improves how reliably the model produces an answer it could already produce (better "Maj@K") rather than adding new abilities ("Pass@K").
- DeepSeek-AI (2025), *DeepSeek-R1* (case study in the Activity Report): GRPO with only rule-based correctness and format rewards; they avoided neural reward models partly because of reward hacking.
- Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*: the GSM8K dataset and the idea of checking answers exactly.

## How this connects to the project
Week 5 is the **honest baseline** for the reproduction (RQ3). Weeks 6 and 7 will use exactly this script, model, data, number of steps and seeds; only the reward function (`--reward`) or the KL coefficient changes. Because GSM8K answers can be checked exactly, the true accuracy can always be measured, even when the training reward is deliberately flawed. That makes reward hacking visible as "training reward goes up, test accuracy does not".

## Reflection
This was the first week where the model had to *produce* answers during training, and it changed how I think about rewards. I expected GRPO with an honest reward to make the model better at math. It did, a little (from 41% to 44%, higher in all three seeds but not significant), but most of what changed was the format: unfinished answers dropped from 12.5% to 2.7%, and two thirds of the newly finished answers were wrong. The small format bonus moved behavior much faster than the correctness reward, which is a warning for Week 6: whatever is easiest to earn gets learned first. I also did not expect the answers to get shorter. The cause was not in my reward function at all but in the 256-token training limit, which gave zero reward to any answer cut off before its final line. The limits around a reward are part of the reward. Writing the GRPO loss myself made the zero-variance problem concrete: in about a quarter of the groups all eight answers got the same reward, so those problems taught nothing. Finally, compute shaped the experiment again: at 100-180 seconds per step, 40 steps per seed was what fit before the deadline, so I kept three seeds and the same budget for Weeks 6 and 7, so that the comparison stays fair even if each run is short.
