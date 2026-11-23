# Learning Document – Week 7

**Topic:** Mitigations: KL penalty, ensembles, process rewards

## Key concepts
- **Two kinds of mitigation.** Some mitigations limit *how far* the policy can move (the KL penalty, PPO's clip range, early stopping). Others change *what is rewarded* (fixing the reward rule, reward-model ensembles, process rewards). The first kind treats the "optimization pressure" root cause; the second treats "misspecification" or "reward-model error".
- **KL penalty:** adds $\beta\,\mathrm{KL}(\pi \,\|\, \pi_{ref})$ to the loss, so moving away from the reference model costs reward. It keeps the policy where the reward was designed and tested. It does not know *which* direction is a hack: it slows every change, good and bad, by the same rule.
- **Fixing the reward (here: conditioning the bonus).** If a bonus is only paid when the answer is correct, a wrong-but-short answer can never beat a correct one, so the hack stops paying. In general: make the "nice to have" part of a reward depend on the "must have" part.
- **Reward-model ensembles** (Coste et al., 2024): train several reward models and use a conservative combination (for example, the minimum or mean minus spread). A policy can fool one reward model more easily than all of them, so the ensemble is harder to over-optimize.
- **Process rewards** (Lightman et al., 2023): reward each reasoning step, not only the final answer. They make it harder to get credit for a lucky or hacked answer, but need step-level labels.
- **Other mitigations in practice:** length normalization or explicit length penalties (as in length-regularized DPO, Week 4), held-out "gold" checks during training, and early stopping when hacking metrics move.
- **Root-cause view:** a mitigation works best when it targets the cause. A brake (KL) is general but blunt; a reward fix is precise but only covers the flaw you already know about.

## Readings
- Coste et al. (2024), *Reward Model Ensembles Help Mitigate Overoptimization*: conservative ensembles reduce over-optimization in best-of-n and PPO (case study in the Activity Report).
- Lightman et al. (2023), *Let's Verify Step by Step*: process supervision selects correct solutions much more reliably than outcome supervision on MATH.
- Gao, Schulman & Hilton (2023): larger KL distance from the start model goes with more over-optimization, which is why a KL penalty is the default brake.

## How this connects to the project
This week answers RQ3 directly. Week 6 produced a measurable hack (the brevity bonus halved test accuracy). This week applies the KL penalty and a reward fix to *the same* hack, alone and together, so their effects can be separated, and it tests the paper's main claim: a mitigation has to target the root cause.

## Reflection
I expected the KL penalty to at least slow the brevity hack, because it is the standard safety brake in RLHF and GRPO. It did not: with the penalty on, the model still cut its answers to about 70 tokens and accuracy fell to 11%. The bonus was simply worth more than the KL cost, so the optimizer paid the cost and kept the shortcut. Changing one line of the reward, so that the brevity bonus only counts for correct answers, fixed it completely: accuracy went back to the honest level and every hacking metric returned to normal. Seeing those two results side by side made the root-cause idea concrete for me. A brake treats every change the same way, while a reward fix removes the reason to hack. The catch is that I could only fix the reward because I knew the flaw; with a learned reward model, the flaw is usually unknown, which is where ensembles come in. This week also taught me about working to a deadline: I had to choose between waiting for all seeds and sending on time, and I chose to report one seed per condition clearly labeled as such, with the remaining seeds still running.
