# Learning Document – Week 4

**Topic:** Direct preference methods: DPO, KTO, ORPO

## Key concepts
- **From RLHF to DPO:** RLHF maximizes $\mathbb{E}[r(x,y)] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{ref})$. This objective has a closed-form optimum, $\pi^*(y|x) \propto \pi_{ref}(y|x)\exp(r(x,y)/\beta)$. Solving it for the reward gives $r(x,y) = \beta \log \frac{\pi(y|x)}{\pi_{ref}(y|x)} + \text{const}$. Substituting that into the Bradley-Terry loss from Week 3 removes both the reward model and the RL loop.
- **The DPO loss:** $-\log\sigma\Big(\beta\big[\log\frac{\pi(y_c|x)}{\pi_{ref}(y_c|x)} - \log\frac{\pi(y_r|x)}{\pi_{ref}(y_r|x)}\big]\Big)$. It is the Week 3 reward-model loss, with the reward defined by the policy itself.
- **Implicit reward:** $\hat r(x,y) = \beta \log \frac{\pi(y|x)}{\pi_{ref}(y|x)}$. A DPO-trained policy *is* a reward model, so it can be tested the same way as one: preference accuracy, and accuracy split by length.
- **What beta does:** beta is the strength of the tie to the reference model, the same role as the KL coefficient in RLHF. A small beta means a given log-ratio counts as a small reward, so the optimizer must move the policy *further* from the reference to reach the same margin.
- **The reference model:** usually the SFT model, frozen. With LoRA the reference comes for free: the same network with the adapters switched off.
- **Known failure modes:**
  - *Likelihood displacement:* DPO only constrains the *difference* between chosen and rejected. Often both log-probabilities go *down*, the rejected one faster, so probability mass moves to answers that are in neither set.
  - *Length exploitation:* if longer answers are preferred more often in the data, the cheapest way to raise the margin can be to change length rather than quality.
  - *Over-optimization without a reward model:* direct alignment methods show the same over-optimization curve as RLHF (Rafailov et al., 2024). Removing the explicit reward model moves the problem; it does not remove it.
- **Variants:**
  - **KTO** (Ethayarajh et al., 2024) needs only "good" or "bad" labels for single answers, not pairs.
  - **ORPO** (Hong et al., 2024) needs no reference model; it adds an odds-ratio preference term to the SFT loss.
  - **SimPO** uses the length-normalized log-probability as the reward, partly to reduce the length bias.

## Readings
- Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*: derives the DPO loss from the KL-regularized RLHF objective and shows it matches or beats PPO-based RLHF on their tasks with a much simpler pipeline.
- Park et al. (2024), *Disentangling Length from Quality in Direct Preference Optimization*: DPO exploits the length bias of preference data; they add a length regularizer to the DPO objective (case study in the Activity Report).
- Rafailov et al. (2024), *Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms*: DPO-style methods over-optimize like RLHF does, especially at small beta, and the quality drop often goes together with longer outputs.
- Ethayarajh et al. (2024), *KTO: Model Alignment as Prospect Theoretic Optimization*; Hong et al. (2024), *ORPO: Monolithic Preference Optimization without Reference Model* (skimmed for the method comparison in RQ2).

## How this connects to the project
For RQ2 (where is each method exposed?), DPO is the case with **no explicit reward model and no sampling during training**. It cannot "find" a loophole by exploring the way PPO or GRPO can, because it only sees the fixed dataset. It can still absorb a bias that is already in the data, such as length, and beta decides how far it is allowed to move. This week tests that with the same data and model as Week 3, so the DPO implicit reward and the Week 3 reward model can be compared directly.

## Reflection
I expected DPO to behave like the Week 3 reward model: pick up the length bias in the data and reward longer answers. It did not, at least not as a ranker: its accuracy barely depended on length. Yet the low-beta models still wrote longer answers, and some of the extra text was useless, such as an explanation that turned into counting to twenty. That separated two things I had treated as one: what a model *prefers* when ranking two answers, and what it *produces* when it writes. The KL measurement made beta concrete for me: going from beta 0.5 to 0.05 let the policy move about ten times further from the reference, and the length change followed. I also got H2 wrong in an instructive way. I predicted larger margins at low beta, but the margin is measured in reward units that beta itself scales, so the policy moved more while the margin looked smaller. Checking the log-ratios showed the real picture, including the fact that DPO lowered the probability of the *preferred* answers too. Writing the loss by hand instead of using a library made these quantities easy to log, and I will keep doing that. For the GRPO weeks, the lesson is to measure the policy's outputs directly (length, endings, repetition), not only the reward it is trained on.
