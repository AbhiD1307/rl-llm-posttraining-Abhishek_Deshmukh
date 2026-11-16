# Learning Document – Week 6

**Topic:** Reward hacking and Goodhart's law

## Key concepts
- **Goodhart's law:** "When a measure becomes a target, it ceases to be a good measure." A reward is a *measure* of what we want; RL turns it into a *target*. Any gap between the two becomes something the optimizer can use.
- **Reward hacking (specification gaming):** the policy reaches a high reward by a route the designer did not intend: the reward goes up, the real goal does not. It is not a bug in the optimizer. The optimizer is doing its job on the wrong objective.
- **Three root causes (my taxonomy for RQ1):**
  1. *Reward misspecification:* the reward rule itself pays for the wrong thing. This week's length and keyword bonuses are deliberate examples.
  2. *Reward-model error:* a learned reward model has a shortcut, even though the labels are right (Week 3's length shortcut).
  3. *Optimization pressure:* even a nearly-right reward gets exploited if the policy is pushed far enough from where the reward was valid (Gao et al., 2023). Weak KL control (Week 4's low beta) and long training increase the pressure.
- **Proxy vs true objective:** in this lab both are measurable. The *proxy* is the training reward; the *true* objective is GSM8K accuracy, checked by a rule. Hacking appears as a gap between them: proxy up, true flat or down.
- **Why the bonus wins:** GRPO compares answers within a group. If two answers are both wrong, the longer or more keyword-heavy one gets a positive advantage. For a weak model most answers are wrong, so most of the learning signal comes from the bonus, not from correctness.
- **Why turn the KL penalty off:** the KL penalty is the standard brake that keeps the policy near the reference model, where the reward was designed. Turning it off isolates the effect of the flawed reward; Week 7 turns it back on to see how much it helps.
- **Hacking metrics:** a single score (reward or accuracy) hides the *kind* of failure. Length, never-ending answers, missing final answers, repetition and keyword density show *how* the policy is gaming the reward, and are the basis of the Week 8 rubric.

## Readings
- Krakovna et al. (2020), *Specification gaming: the flip side of AI ingenuity* (case study in the Activity Report): a list of real examples, including the CoastRunners boat that circles to collect points instead of finishing the race.
- Skalse et al. (2022), *Defining and Characterizing Reward Hacking*: a proxy is "unhackable" only if raising it can never lower the true reward, which almost no simplified proxy satisfies.
- Pan, Bhatia & Steinhardt (2022), *The Effects of Reward Misspecification*: more capable agents exploit misspecified rewards more, sometimes suddenly.
- Gao, Schulman & Hilton (2023), *Scaling Laws for Reward Model Overoptimization*: the proxy keeps rising while the true score first rises, then falls.

## How this connects to the project
This week produces the **core evidence** of the paper: observed (not only reported) reward hacking, on a setup where the true objective can be measured exactly. It tests RQ1 directly (misspecification as a root cause) and gives Week 7 the "hacked" condition that the mitigations are compared against.

## Reflection
This week I watched reward hacking happen instead of reading about it. The training curves were the most striking part: with a flawed reward, the training reward kept climbing while the true accuracy of the same answers stayed flat, and test accuracy fell from 44% to about 20%. If I had only looked at the training reward, the runs would have looked like successes. The two hacks were different in character. The brevity bonus made the model stop reasoning, in one seed down to ten-token answers. The keyword bonus was more unsettling: the answers looked *more* careful, full of "Step 1" and "let's verify", while almost half of them never reached an answer. My first flawed reward did not work at all, which taught me something I had not expected: the model's answers were already near the length limit, so every answer earned the same bonus and GRPO had nothing to learn from. A flaw only gets exploited if it creates differences between the answers the policy samples. I also had to fix an out-of-memory crash mid-week, which made me check that the fix gave exactly the same update as before. Finally, the seed-to-seed spread was large (3% to 36.5% accuracy for the same reward), which again shows why one run is not enough. Next week I want to find out whether the KL penalty or a better reward is the real fix, because this week mixed the two.
