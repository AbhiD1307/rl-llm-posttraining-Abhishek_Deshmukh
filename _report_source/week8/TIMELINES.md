<div class="title"><div class="kicker">Independent Study</div><h1>Timelines: Week 8 (Nov 30)</h1></div>

**Project:** Reinforcement Learning for LLM Post-Training: Reward Design and Reward Hacking

**Status:** Weeks 1-8 completed. This file plans the rest of the study. Each week's code
and results are added only when that week is done.

## Timeline and status

| Week | Date (Mon) | Topic | Deliverables | Status |
| --- | --- | --- | --- | --- |
| 1 | Oct 12 | Kickoff: plan, environment setup, reading roadmap | Kickoff Report, updated proposal, repository link | ✅ Completed |
| 2 | Oct 19 | RL foundations, policy gradients, PPO | Activity Report (REINFORCE + PPO labs), Learning Document, Final Research Paper Proposal | ✅ Completed |
| 3 | Oct 26 | RLHF: reward models and preference learning | Activity Report (reward-model lab + case study), Learning Document | ✅ Completed |
| 4 | Nov 2 | Direct preference methods: DPO, KTO, ORPO | Activity Report (DPO lab + case study), Learning Document | ✅ Completed |
| 5 | Nov 9 | GRPO and verifiable rewards | Activity Report (GRPO on GSM8K + case study), Learning Document, Annotated Bibliography | ✅ Completed |
| 6 | Nov 16 | Reward hacking and Goodhart's law | Activity Report (flawed-reward lab + case study), Learning Document | ✅ Completed |
| 7 | Nov 23 | Mitigations: KL penalty, ensembles, process rewards | Activity Report (mitigation lab + case study), Learning Document | ✅ Completed |
| 8 | Nov 30 | Evaluating RL-tuned models; sycophancy, emerging trends | Activity Report (evaluation rubric), Learning Document, Full Paper Draft | ✅ Completed |
| 9 | Dec 7 | Final submission | Final Research Paper, final code repository | ⏳ Awaiting |

## Research questions

1. **RQ1. Why does reward hacking happen?** Can documented hacking behaviors be grouped by
   root cause: reward misspecification, reward-model error, or optimization pressure?
2. **RQ2. Where is each method exposed?** How do PPO, DPO and GRPO differ in KL control,
   advantage estimation and reward signal, and where is each most open to hacking?
3. **RQ3. Do mitigations work?** On a small, controlled reproduction (GRPO on GSM8K), does a
   KL penalty and/or a more robust reward stop the hacking a flawed reward causes?
4. **RQ4. Can we detect it?** Does a rubric catch hacking that a single score hides,
   and do two raters agree on it?

## How the weeks build on each other

```
Wk 1-2  policy gradients, baseline, PPO  -> how the optimizer behaves (and collapses)
Wk 3    reward model from preferences    -> where learned rewards get shortcuts
Wk 4    DPO (no explicit reward model)   -> implicit reward, beta as KL strength
Wk 5    GRPO + verifiable reward         -> honest baseline for Weeks 6-7
Wk 6    GRPO + flawed reward             -> observed hacking   (RQ1, RQ3)
Wk 7    GRPO + mitigations               -> does it stop?      (RQ3)
Wk 8    rubric + rater agreement         -> can we detect it?  (RQ4)
Wk 9    final paper                      -> RQ1-RQ4 answered
```

Weeks 5-7 share one setup (model, data, steps, seeds). The only thing that changes is
the reward or the KL coefficient, so any difference in behavior can be attributed to it.

## Rules that apply every week (from Week 1's lesson)

Week 1 showed that one seed can mislead: seed 0 suggested a large baseline benefit,
but 5 seeds showed no significant difference. So every week:
- Run **at least 3 seeds** (5 for cheap CPU labs) and report mean, spread and per-seed values.
- Keep a **reference point**: random policy, base model, or the honest-reward run.
- Export results to **`result/weekN/xlsx_png/weekN_results.xlsx`** (summary, per-run and raw sheets) plus a plot.
- Write down what was **expected before running** and compare it afterwards.
- Log GPU runs in Weights & Biases. Keep large checkpoints out of git.

## Week-by-week plan

### Week 2 (Oct 19): RL foundations, policy gradients, PPO
- **Build:** full REINFORCE lab (500 episodes, 10 seeds, lr 1e-2 vs 1e-3); PPO on CartPole
  (stable-baselines3) with clip range 0.1 / 0.2 / 0.4; a learning-curve plot comparing them.
- **Proof:** episodes to reach return 475; mean and spread over seeds; number of collapsed runs.
- **Hypothesis:** the Week 1 collapse is mostly caused by the learning rate; PPO's clipping
  gives fewer collapsed runs than REINFORCE.
- **Why it matters later:** clipping and KL control are the same tools that limit how hard
  an LLM can chase a reward. Seeing them work on a small problem first makes the GRPO results readable.
- **Also due:** Final Research Paper Proposal.

### Week 3 (Oct 26): RLHF, reward models and preference learning
- **Build:** a Bradley-Terry reward model on public preference pairs
  (`trl-lib/ultrafeedback_binarized`). Planned with Qwen2.5-0.5B; run with SmolLM2-135M-Instruct
  with LoRA, because 0.5B did not fit in 16 GB at 512 tokens. Standard vs length-balanced data, 3 seeds each.
- **Proof:** preference accuracy on held-out pairs; correlation between reward and response length.
- **Hypothesis:** reward correlates positively with length, a shortcut the policy could later exploit.
- **Why it matters later:** this is the "reward-model error" root cause in the taxonomy.
- **Case study:** length bias in RLHF reward models (Singhal et al., 2023).

### Week 4 (Nov 2): DPO, KTO, ORPO
- **Build:** DPO with LoRA at beta 0.05 / 0.1 / 0.5 (SmolLM2-135M-Instruct, same data as Week 3, 3 seeds each).
- **Proof:** reward margins, preference accuracy, average output length versus the base model.
- **Hypothesis:** lower beta (weaker implicit KL) gives larger margins but longer, drifting outputs.
- **Why it matters later:** shows that removing an explicit reward model does not remove
  over-optimization; it moves it into beta.
- **Case study:** DPO length exploitation / over-optimization of direct alignment methods.

### Week 5 (Nov 9): GRPO and verifiable rewards
- **Build:** GRPO on GSM8K with a correctness + format reward (Qwen2.5-0.5B-Instruct, LoRA).
- **Proof:** test accuracy (200 held-out problems) before vs after training; average length; training reward curve.
  Run: 3 seeds x 40 steps (2 problems x 8 answers per step); Weeks 6-7 use the same budget.
- **Why it matters later:** this is the **honest baseline** that Weeks 6 and 7 are compared against.
  It is also the closest part of the study to my thesis's GRPO work.
- **Also due:** Annotated Bibliography (at least 10 sources).
- **Case study:** GRPO in DeepSeekMath / DeepSeek-R1 and the role of rule-based rewards.

### Week 6 (Nov 16): Reward hacking and Goodhart's law
- **Build:** the same GRPO setup with deliberately flawed rewards (length, reasoning-sounding
  keywords), KL penalty off. Run: brevity bonus and keyword bonus, 3 seeds each, plus a long-answer
  pilot (1 seed; its bonus was saturated, so it could not be hacked).
- **Proof (the core evidence of the paper):** training reward goes **up** while test accuracy
  stays flat or goes **down**. Hacking metrics per run: average length, repeated-line ratio,
  keyword density, share of outputs with no final answer. Saved output samples, labeled by
  behavior type.
- **Why it matters later:** gives observed (not only reported) examples for the taxonomy.
- **Case study:** a documented specification-gaming case (e.g., the CoastRunners boat race).

### Week 7 (Nov 23): Mitigations
- **Build:** three runs on the same setup: (a) flawed reward + KL penalty; (b) robust reward
  (correctness + length and repetition penalties); (c) both.
- **Proof:** a table of accuracy and the hacking metrics for: baseline (Wk 5), hacked (Wk 6),
  and (a), (b), (c). A mitigation "works" if hacking metrics return toward the baseline
  without losing accuracy.
- **Hypothesis:** the KL penalty slows hacking but does not stop it. Fixing the reward does.
  This would match the root-cause view: the mitigation has to target the cause.
- **Case study:** reward-model ensembles (Coste et al., 2023) or process rewards (Lightman et al., 2023).

### Week 8 (Nov 30): Evaluating RL-tuned models; sycophancy and emerging trends
- **Build:** a 4-criterion rubric (correct, reasoning, concise, hacking), applied blind to the
  saved samples from Weeks 5-7 by two raters (me + a classmate or an LLM judge).
  Done: rule-based rater on all 4,000 answers; blind 60-answer sheet for the human rater.
  Also: the weekly labs combined into four final code files in `labs/week8/`.
- **Proof:** Cohen's kappa per criterion; mean rubric score per run.
- **Also due:** Full Paper Draft (moved here from Week 7).
- **Why it matters later:** shows whether hacking is visible to a rubric when a single score
  (accuracy or reward) hides it. This answers RQ4.

### Week 9 (Dec 7): Final submission
- **Final paper:** taxonomy of reward hacking by root cause (RQ1), method comparison (RQ2),
  reproduction results (RQ3), evaluation (RQ4), limitations.
- **Final repository:** all labs, results workbooks, plots, and one-command reproduction steps.

## Expected evidence for the final paper

| Paper claim | Evidence from | Form |
| --- | --- | --- |
| Optimizers can collapse or over-shoot without constraints | Weeks 1-2 | learning curves, collapsed-run counts |
| Learned rewards pick up shortcuts | Week 3 | accuracy when the preferred answer is longer vs shorter, padding probe |
| Weaker KL means more drift, even without RL | Week 4 | KL from reference and answer length vs beta |
| A flawed reward is hacked while accuracy does not improve | Weeks 5-6 | reward vs accuracy curves, labeled samples |
| Mitigations work only when they target the root cause | Week 7 | comparison table over 5 runs |
| Hacking is detectable with a rubric | Week 8 | kappa and rubric scores |

## Ideas to make the study stronger (if time allows)

- **Over-optimization curve:** in Week 6, plot the proxy reward and true accuracy against
  KL distance from the start model, a small version of Gao et al. (2023).
- **Hacking dashboard:** one script that computes all the hacking metrics for any run, reused in Weeks 5-8.
- **Early-warning check:** see whether the hacking metrics rise *before* accuracy drops.
  This would be useful for my thesis, to stop a run early.
- **Second task:** repeat the Week 6 lab on a second public dataset to see whether the same
  hacking appears.

## Link to the thesis (kept separate)

The thesis (CSS 601) compares LoRA/QLoRA SFT with GRPO. This study gives me the RL background
for that: how to design a reward, how to spot hacking early, and which mitigation to use.
The study uses no iCare data, no mental-health tasks and no DAIS GPUs.

## Risks

| Risk | Plan |
| --- | --- |
| Colab GPU limits or time-outs | 0.5B model, LoRA, short runs, save checkpoints |
| GRPO runs too slow for several seeds | 3 seeds minimum; reduce training steps before reducing seeds |
| Hacking does not appear | Raise the flawed reward's weight, turn KL off, train longer |
| A single result misleads (as in Week 1) | Always multiple seeds plus a reference point |
