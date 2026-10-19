<div class="title"><div class="kicker">Independent Study</div><h1>Final Research Paper Proposal (Oct 19)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Course:** CSS 600 Independent Study, Autumn 2026

**Submitted:** Mon Oct 19, 2026 (Week 2)

## Working title
**Why Reward Hacking Happens: A Root-Cause Taxonomy of Reward Hacking in RL Post-Training of Language Models, with a Small-Scale Reproduction**

## 1. Problem
Reinforcement learning (RL) post-training (RLHF with PPO, direct preference methods such as DPO,
and GRPO with verifiable rewards) optimizes a language model against a reward signal. When that
signal is imperfect, the model can raise its score without doing the intended task: it pads
answers, flatters the user, games an output format, or exploits a learned reward model. This is
*reward hacking*, an instance of Goodhart's law (Amodei et al., 2016; Skalse et al., 2022).

Reports of reward hacking are spread across RL theory papers, alignment papers, model technical
reports and practitioner write-ups. They are usually organized by *what the model did* (length,
sycophancy, format), not by *why it happened*. That makes it hard to pick a mitigation, because
the same behavior can come from different causes. For example, long answers can come from a reward
model that prefers length (Singhal et al., 2023) or from a hand-written reward that pays per token.

## 2. Research questions
- **RQ1.** Can documented reward-hacking behaviors be grouped by root cause: (a) reward
  misspecification, (b) reward-model error or over-optimization, (c) optimization pressure?
- **RQ2.** How do PPO, DPO and GRPO differ in KL control, advantage estimation and reward signal,
  and where is each method most exposed to hacking?
- **RQ3.** In a controlled reproduction (GRPO on GSM8K), does a KL penalty and/or a more robust
  reward prevent the hacking caused by a deliberately flawed reward?
- **RQ4.** Does a simple rubric detect hacking that a single score hides, and do two raters agree?

## 3. Expected contribution
1. A **taxonomy** that maps each reward-hacking behavior to its root cause and to the mitigation
   designed for that cause.
2. A **side-by-side analysis** of where PPO, DPO and GRPO are exposed to hacking.
3. A **small, fully reproducible experiment** (public data, a 0.5B model, open code) that shows hacking
   being caused and then mitigated, so the taxonomy rests on observed as well as reported behavior.

**Hypothesis to test (RQ3):** a mitigation works only if it targets the root cause. A KL penalty
should slow hacking caused by a misspecified reward but not remove it. Fixing the reward should
remove it.

## 4. Method
**4.1 Structured literature review (RQ1).** Sources: peer-reviewed papers, arXiv preprints, model
technical reports and benchmark papers from 2016 onward. Inclusion: the source documents a concrete
reward-hacking or specification-gaming behavior, or a mitigation evaluated against one. Each case is
coded on: behavior type; root cause (a/b/c above); training method (PPO / DPO / GRPO / other);
mitigation tried; and evidence type (measured vs anecdotal). The coding sheet will be kept in the
repository so the classification can be checked.

**4.2 Method analysis (RQ2).** For PPO, DPO and GRPO, compare: where the reward comes from, how the
advantage is estimated (critic, implicit, or group-relative), and how drift from the reference model
is limited (clipping, KL penalty, beta). The weekly labs supply first-hand evidence: PPO clipping
(Week 2), reward models (Week 3), DPO's beta (Week 4), GRPO (Week 5).

**4.3 Controlled reproduction (RQ3).** Qwen2.5-0.5B-Instruct with LoRA, trained with GRPO (Hugging
Face `trl`) on GSM8K (Cobbe et al., 2021), with five settings that differ only in reward or KL:

| Run | Reward | KL penalty |
| --- | --- | --- |
| Baseline (Week 5) | correctness + format | on |
| Hacked (Week 6) | flawed: length + reasoning keywords | off |
| Mitigation A (Week 7) | flawed | on |
| Mitigation B (Week 7) | correctness + length and repetition penalties | off |
| Mitigation C (Week 7) | correctness + penalties | on |

Metrics: held-out test accuracy (200 problems), training reward, average length, repeated-line
ratio, keyword density, and the share of outputs with no final answer. Hacking is shown when the
training reward rises while accuracy stays flat or falls. At least 3 seeds per setting where compute
allows; results reported as mean, spread and per-seed values.

**4.4 Evaluation (RQ4).** A 4-criterion rubric (correct, reasoning, concise, hacking), each scored
0-2, applied blind to saved samples from all runs by two raters. Agreement measured with Cohen's kappa.

## 5. Evidence so far
Weeks 1-2 already show a small-scale version of the problem: plain policy-gradient updates can drive
a policy into a degenerate, near-deterministic behavior (REINFORCE runs that collapsed below the
random policy), and Week 1 showed that a single seed can give a misleading result. Both lessons
shape the method: report several seeds, and measure the constraint mechanisms (clipping, KL) directly.

## 6. Planned paper outline
1. Introduction
2. Background: RLHF with PPO, DPO, GRPO and verifiable rewards; Goodhart's law
3. Method: case collection and coding
4. Taxonomy of reward hacking by root cause
5. Mitigations mapped to root causes
6. Reproduction: baseline vs hacked vs mitigated GRPO runs
7. Evaluation with a rubric; rater agreement
8. Discussion and limitations
9. Conclusion

## 7. Timeline
| Date | Milestone |
| --- | --- |
| Oct 19 | This proposal |
| Oct 26 - Nov 2 | Reward-model and DPO labs; collect and code literature cases |
| Nov 9 | Annotated bibliography (at least 10 sources); GRPO baseline |
| Nov 16 | Reward-hacking run; first taxonomy draft |
| Nov 23 | Mitigation runs; **full paper draft** |
| Nov 30 | Rubric evaluation; revise draft |
| Dec 7 | **Final paper** and final code repository |

## 8. Scope and limitations
Small models (about 0.5B parameters), one main task (GSM8K) and limited compute (free Colab GPU),
so the reproduction illustrates mechanisms rather than measuring effects at frontier scale.
All data is public. The study uses no iCare data, no mental-health tasks and no DAIS GPUs, and is
separate from my CSS 601 thesis.

## 9. Initial bibliography
1. Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., & Mané, D. (2016). Concrete problems in AI safety. arXiv:1606.06565.
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
3. Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*.
4. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. *NeurIPS 2023*.
5. Shao, Z., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300.
6. Skalse, J., Howe, N., Krasheninnikov, D., & Krueger, D. (2022). Defining and characterizing reward hacking. *NeurIPS 2022*.
7. Pan, A., Bhatia, K., & Steinhardt, J. (2022). The effects of reward misspecification: Mapping and mitigating misaligned models. *ICLR 2022*.
8. Gao, L., Schulman, J., & Hilton, J. (2023). Scaling laws for reward model overoptimization. *ICML 2023*.
9. Singhal, P., Goyal, T., Xu, J., & Durrett, G. (2023). A long way to go: Investigating length correlations in RLHF. arXiv:2310.03716.
10. Sharma, M., et al. (2023). Towards understanding sycophancy in language models. arXiv:2310.13548.
11. Coste, T., Anwar, U., Kirk, R., & Krueger, D. (2023). Reward model ensembles help mitigate overoptimization. arXiv:2310.02743.
12. Lightman, H., et al. (2023). Let's verify step by step. arXiv:2305.20050.
13. Cobbe, K., et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
