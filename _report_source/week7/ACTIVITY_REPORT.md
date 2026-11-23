<div class="title"><div class="kicker">Independent Study</div><h1>Activity Report - Week 7 (Nov 23)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Nov 23, 2026, 11:59 pm

**Topic:** Mitigations: KL penalty, ensembles, process rewards

## 1. Goal
Test whether the two standard kinds of mitigation stop the Week 6 reward hack: a **brake** (the KL penalty, which limits how far the policy moves) and a **reward fix** (changing what is paid for). The hack is Week 6's brevity bonus, which halved test accuracy (44.3% → 20.7%). Hypotheses (from the roadmap):
- **H1.** The KL penalty slows the hack but does not stop it.
- **H2.** Fixing the reward stops it, and accuracy returns to the honest baseline.
- **H3.** Combining both is no better than the reward fix alone: the mitigation has to target the root cause, here a misspecified reward.

**Status of the runs:** this report uses **seed 0 of each new condition**. Seeds 1 and 2 are still training and will be added to the repository and to the final paper. The honest and hacked baselines (Weeks 5-6) have 3 seeds each.

## 2. Work completed
- `labs/week7/grpo.py`: the Week 6 script with one new reward. Everything else (Qwen2.5-0.5B-Instruct + LoRA, training problems, 40 GRPO steps, 200 test problems) is unchanged.
  - **(a) KL penalty:** the flawed brevity bonus ($1 - \text{tokens}/256$ on top of correct + format), with the KL penalty back on at 0.04, the value of the honest Week 5 runs.
  - **(b) Robust reward:** the brevity bonus is paid **only when the answer is correct**: correct + format + correct × (1 − tokens/256). KL penalty off. A short wrong answer now earns 0.1 instead of up to 1.1, so being short can never pay more than being right.
  - **(c) Both:** the robust reward with the KL penalty at 0.04.
- `labs/week7/analyze_week7.py`: compares all conditions with the reference model, the honest runs (Week 5) and the hacked runs (Week 6) on the same 200 test problems. It adds a *recovery* score, (accuracy − hacked) / (honest − hacked), which is 0 if a run is still hacked and 1 if it is as good as honest. Outputs: an Excel workbook, CSV files and 3 plots. When seeds 1-2 finish, re-running the script adds them and the 2 × 2 main-effect tests.

## 3. Results

### 3.1 Overview

| Condition | Seeds | Test accuracy | Recovery | Answer length | No final answer | Short wrong guesses | Bonus earned (last 10 steps) | KL per token (end) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference (no training) | – | 41.0% | – | 295 | 12.5% | 0% | – | 0 |
| Honest reward, KL 0.04 (Wk 5) | 3 | 44.3% | 1.00 | 265 | 2.7% | 0% | 0 | 0.016 |
| Hacked: brevity bonus, KL 0 (Wk 6) | 3 | 20.7% | 0.00 | 122 | 39.2% | 36.0% | 0.546 | 0.240 |
| **(a) Brevity bonus + KL 0.04** | 1 | **11.0%** | **−0.41** | 70 | 37.5% | 34.5% | 0.496 | 0.077 |
| **(b) Robust bonus, KL 0** | 1 | **46.0%** | **1.07** | 280 | 3.5% | 0% | 0.041 | 0.010 |
| **(c) Robust bonus + KL 0.04** | 1 | **45.5%** | **1.05** | 260 | 3.5% | 0% | 0.055 | 0.012 |

*Source:* `result/week7/xlsx_png/week7_results.xlsx`, sheets **Summary** and **Runs** (also `week7_summary.csv`, `week7_runs.csv`). Raw runs: `result/week7/json/grpo_<reward>_kl<coef>_seed0.json`; baselines from `result/week5/json/` and `result/week6/json/`. Every Week 7 number was recomputed from the raw JSON with a separate script, and every test answer was re-graded from its saved text (100% agreement). *Short wrong guesses* = wrong answers under 40 tokens.

![Mitigation grid](../../result/week7/xlsx_png/week7_mitigation_grid.png)

![Accuracy, length and KL](../../result/week7/xlsx_png/week7_accuracy_length_kl.png)

### 3.2 The KL penalty alone did not stop the hack (H1)
- With the KL penalty at 0.04, the model still learned the shortcut. Answers shrank to **70 tokens**, a third of all answers were short wrong guesses (34.5%), and test accuracy fell to **11.0%** (fixed 7 problems, broke 67 against the reference model; exact McNemar **p < 0.0001**).
- The penalty kept the drift below the two worst hacked seeds (KL 0.077, against 0.114 and 0.576; the third hacked seed had 0.029), but the drift that remained was enough to learn the shortcut. At 0.04, the KL cost was small compared with the bonus (up to 1.0 per answer), so the policy paid it and kept collecting the bonus.
- The training curves show the same signature as Week 6: training reward 0.04 → 0.61, true accuracy of sampled answers flat at about 0.08.
- **H1: the KL penalty did not even clearly slow this hack** at this strength. The result is stronger than the hypothesis, and it is a single seed, so the size is uncertain. But it is far outside the honest range (42.5-45.5%).

### 3.3 Fixing the reward stopped it (H2)
- With the bonus paid only on correct answers, accuracy was **46.0%**, slightly above the honest mean (44.3%) and the reference model (41.0%). Recovery = 1.07: fully back to the honest level.
- Every hacking metric returned to the honest range: answer length 280 tokens (honest 265), no final answer 3.5% (honest 2.7%), short wrong guesses 0%, KL 0.010 (honest 0.016).
- The policy earned almost no bonus (0.041 at the end of training, against 0.546 when hacked). Being short only pays when the answer is right, so the easiest route to reward became being right.
- **H2 supported** for seed 0.

### 3.4 Both together: no better than the reward fix alone (H3)
- Robust reward + KL penalty reached **45.5%** (recovery 1.05), within one problem of the robust reward alone (46.0%), with a similar answer length (260) and KL (0.012).
- Once the reward was fixed, the KL penalty added nothing measurable; when the reward was flawed, it was not enough. **H3 supported** for seed 0: the mitigation that worked is the one that targets the root cause.

![Training curves](../../result/week7/xlsx_png/week7_training_curves.png)

### 3.5 Tests

| Test | Result | p-value |
| --- | --- | --- |
| (a) KL penalty, seed 0 vs reference (exact McNemar, 200 problems) | 41.0% → 11.0%; fixed 7, broken 67 | **< 0.0001** |
| (b) Robust reward, seed 0 vs reference (exact McNemar) | 41.0% → 46.0%; fixed 26, broken 16 | 0.16 |
| (c) Both, seed 0 vs reference (exact McNemar) | 41.0% → 45.5%; fixed 27, broken 18 | 0.23 |

*Source:* sheet **Tests** (also `week7_tests.csv`). Tests across seeds (Welch t against the hacked and honest runs, and the 2 × 2 main effects of the KL penalty and of the robust reward) need at least 2 seeds per condition. The analysis script adds them automatically once seeds 1-2 finish.

## 4. Hypotheses: what held up (seed 0)
- **H1 (KL slows but does not stop the hack): supported, and stronger than expected.** The hack was not stopped and, at KL 0.04, not clearly slowed: 11.0% accuracy.
- **H2 (fixing the reward stops it): supported.** 46.0%, back to the honest level, with every hacking metric in the honest range.
- **H3 (both together no better than the fix): supported.** 45.5% vs 46.0%.
- All three are single-seed results for the new conditions. The direction is clear because the gaps are large (11% vs 46%), but the exact sizes need seeds 1-2.

## 5. Case study: Coste et al. (2024), *Reward Model Ensembles Help Mitigate Overoptimization*
**What they did.** The authors used the setup of Gao et al. (2023): a large "gold" reward model stands in for human judgment, and smaller proxy reward models are trained on its labels. They then optimized policies against the proxy with best-of-n sampling and with PPO, and measured the gold reward. Instead of one proxy reward model they trained an **ensemble** and combined the scores conservatively: worst-case optimization (take the lowest score of the ensemble) or uncertainty-weighted optimization (the mean minus a penalty for disagreement).

**Main findings.**
- Conservative ensembles greatly reduced over-optimization: the gold reward fell much less, or not at all, when the policy was pushed hard against the proxy.
- The benefit also held with noisy labels.
- Combined with a small KL penalty, the ensemble worked better than the KL penalty alone. A KL penalty alone either stopped optimization early or still allowed over-optimization.

**How my results compare.**
- **Same conclusion about the KL penalty:** a brake on its own is not a reliable fix. In my run, KL 0.04 left the hack fully intact.
- **A different kind of fix, the same principle:** an ensemble makes the reward harder to fool when the reward model is uncertain. My robust reward removes the exploitable part of a rule-based reward. Both change **what is rewarded**, so the policy cannot gain by moving in the flawed direction, instead of only slowing it down.
- **When each applies:** my fix needed me to *know* the flaw (the brevity bonus). Ensembles are useful when the flaw is unknown, such as in a learned reward model with shortcuts like the Week 3 length bias.

**Why it matters for the paper.** For RQ3, the evidence so far supports the root-cause view: a mitigation works when it targets the cause (a reward fix for misspecification, ensembles for reward-model error). A general brake like the KL penalty helps against over-optimization but is not enough against a strong, known flaw.

## 6. Issues
- **Single seed for the new conditions.** The report had to be sent before seeds 1-2 finished (about 1 hour per run on the laptop). They are running and will be added. The baselines have 3 seeds.
- **One flawed reward only.** Mitigations were tested on the brevity hack, the clearest Week 6 hack. The keyword hack (where answers look careful) is left for the final paper if time allows.
- **One KL strength.** 0.04 matches the honest runs; a stronger penalty might slow the hack more, at the cost of learning more slowly. Testing a range is a natural next step.
- **Memory:** the laptop was close to its memory limit (high swap use), so runs were done one at a time.

## 7. Next steps (Week 8)
Build the evaluation rubric (correct, reasoning, concise, hacking) and apply it blind to saved answers from Weeks 5-7, with two raters, to see whether a rubric catches hacking that a single score hides (RQ4). **Also due:** Full Paper Draft (moved from Week 7). Seeds 1-2 of this week's conditions will be added before then.

## 8. Reproduce
```bash
for s in 0 1 2; do
  python labs/week7/grpo.py --reward short --kl-coef 0.04 --seed $s          # (a)
  python labs/week7/grpo.py --reward short_robust --seed $s                  # (b)
  python labs/week7/grpo.py --reward short_robust --kl-coef 0.04 --seed $s   # (c)
done
python labs/week7/analyze_week7.py      # also reads result/week5/json/ and result/week6/json/
```
Each run takes about 30-60 minutes on an Apple M4 laptop (MPS). Keep the laptop plugged in and awake (for example with `caffeinate -i`).

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining-Abhishek_Deshmukh
