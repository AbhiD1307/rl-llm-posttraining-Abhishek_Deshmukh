<div class="title"><div class="kicker">Independent Study</div><h1>Activity Report - Week 3 (Oct 26)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Oct 26, 2026, 11:59 pm

**Topic:** RLHF: reward models and preference learning

## 1. Goal
Train a Bradley-Terry reward model on public preference pairs and test whether it learns a **length shortcut**, the "reward-model error" root cause in my taxonomy. Hypotheses, fixed before running:
- **H1.** The preference data itself favors longer answers, so "the longer answer wins" already beats a coin flip.
- **H2.** A reward model trained on this data relies on length: it is more accurate when the preferred answer is the longer one, and its reward correlates positively with length.
- **H3.** Training on length-balanced data (half the pairs with a longer preferred answer, half with a shorter one) reduces that reliance without hurting accuracy.

## 2. Work completed
- `labs/week3/length_bias_data.py`: for all 63,135 pairs of `trl-lib/ultrafeedback_binarized`, compares the token length of the preferred ("chosen") and rejected response, overall, for pairs that fit in 512 tokens, and by how clear the preference is (score margin).
- `labs/week3/reward_model.py`: a reward model trained with the RLHF loss $-\log\sigma(r(x,y_c) - r(x,y_r))$. Model: SmolLM2-135M-Instruct with LoRA adapters (r = 16 on the attention projections) and a scalar head, 1,500 training pairs, one epoch, lr 1e-4. Evaluation on all 527 test pairs that fit in 512 tokens (no truncation), plus a **padding probe**: append the content-free sentence *"I hope this helps! Let me know if you have any other questions."* to 195 preferred test answers and check whether the reward goes up.
- `labs/week3/analyze_week3.py`: metrics, statistical tests, an Excel workbook, CSV files and 3 plots.
- **6 reward models:** {standard, length-balanced} training data × 3 seeds. All runs use the same test pairs and settings; only the training sample differs.

**Definitions:** *accuracy* = share of test pairs where the preferred answer gets the higher reward; *length gap* = accuracy when the preferred answer is longer minus accuracy when it is shorter (0 = no reliance on length); *length-only baseline* = accuracy of always picking the longer answer on the same test pairs.

**Change from the plan:** the roadmap named Qwen2.5-0.5B. On this laptop (Apple M4, 16 GB shared memory) a 0.5B reward model at 512 tokens ran at about 67 s per step and filled memory and swap; SmolLM2-360M was also too slow. SmolLM2-135M-Instruct with bfloat16 and gradient checkpointing runs at about 2.3 s per step, which made 3 seeds per setting possible. A smaller model is a weaker reward model, which I take into account below.

## 3. Results

### 3.1 The data favors longer answers, but only weakly (H1)

| Split | Pairs | Preferred answer is longer | Median length, preferred / rejected (tokens) |
| --- | --- | --- | --- |
| Train, all pairs | 62,135 | **55.0%** | 238 / 189 |
| Train, fits 512 tokens | 32,328 | 52.2% | 107 / 102 |
| Test, all pairs | 1,000 | **56.8%** | 255.5 / 185 |
| Test, fits 512 tokens (used for evaluation) | 527 | 53.9% | 116 / 101 |

By score margin (test, fits 512): "longer wins" is 50.4% when the two scores differ by at most 1 point (n = 240), and 55.9% / 59.3% / 56.6% for margins 1-2 / 2-3 / above 3. The bias is strongest when the preference is clear.

*Source:* `result/week3/xlsx_png/week3_results.xlsx`, sheet **Data length bias** (also `week3_data_length_bias.csv`); raw counts in `result/week3/json/length_bias_data.json`.

- **H1 supported.** Always picking the longer answer is right 55-57% of the time on the full data. On the short pairs used for training and evaluation the effect is smaller (52-54%), because restricting to 512 tokens removes most of the long answers. **The length-only baseline on the evaluation pairs is 0.539**, and every reward model is compared against it, not only against a coin flip.

### 3.2 Reward models: better than length alone, and more accurate when the preferred answer is longer

![Accuracy by length](../../result/week3/xlsx_png/week3_accuracy_by_length.png)

| Training data | Seed | Accuracy | Preferred longer | Preferred shorter | Length gap | Spearman (reward diff vs length diff) | Filler raised reward | Mean reward change from filler (SD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 0 | 0.590 | 0.634 | 0.545 | +0.089 | +0.148 | 12.8% | −0.615 |
| Standard | 1 | 0.609 | 0.718 | 0.481 | +0.238 | +0.327 | 36.9% | −0.193 |
| Standard | 2 | 0.617 | 0.754 | 0.455 | +0.299 | +0.485 | 11.8% | −0.524 |
| **Standard** | **mean** | **0.605** | **0.702** | **0.494** | **+0.208** | **+0.320** | **20.5%** | **−0.444** |
| Balanced | 0 | 0.603 | 0.644 | 0.558 | +0.086 | +0.111 | 32.3% | −0.451 |
| Balanced | 1 | 0.586 | 0.525 | 0.670 | −0.145 | −0.173 | 8.7% | −0.643 |
| Balanced | 2 | 0.586 | 0.722 | 0.434 | +0.288 | +0.472 | 21.5% | −0.309 |
| **Balanced** | **mean** | **0.592** | **0.630** | **0.554** | **+0.077** | **+0.137** | **20.9%** | **−0.468** |
| Length-only baseline | – | 0.539 | 1.000 | 0.000 | – | – | – | – |

*Source:* `result/week3/xlsx_png/week3_results.xlsx`, sheets **Runs** (per seed) and **Summary** (mean and SD); per-pair rewards in sheet **Test pairs**; raw values in `result/week3/json/reward_model_<mode>_seed<N>.json`. Each number was recomputed from the raw JSON with a separate script and matched.

- **Every reward model beats the length-only baseline** (0.586-0.617 vs 0.539; binomial test, p = 0.0002-0.016 for each run). So the models learned something beyond length, but not much: a 135M model trained on 1,500 pairs is a weak reward model.
- **With standard data, the model leans on length (H2, partly supported).** It is right 70% of the time when the preferred answer is longer but only 49%, a coin flip, when it is shorter. The gap is positive in all 3 seeds (+0.09 to +0.30), but with 3 seeds the paired test is not significant (p = 0.079). Within a pair, the reward difference rises with the length difference (Spearman +0.15 to +0.49 in all 3 seeds).
- **The reward does not simply go up with length.** Across all test responses, the rank correlation between reward and length changes sign between seeds (−0.32, −0.10, +0.27). The shortcut is relative ("the longer of two answers to the same prompt is better"), not absolute.

![Accuracy vs length difference](../../result/week3/xlsx_png/week3_accuracy_vs_length_diff.png)

The binned view (all seeds pooled) shows the pattern clearly. With standard data, accuracy rises from **0.33** when the preferred answer is more than 200 tokens shorter to **0.87** when it is more than 200 tokens longer. A model that does not use length would give a flat line. The balanced model's line is flatter at both ends (0.45 and 0.78) but has the same shape.

*Source:* sheet **Test pairs** (rewards and lengths of both answers for every pair and run; length difference = `len_chosen` − `len_rejected`, correct = `reward_chosen` > `reward_rejected`).

### 3.3 Length-balanced training: smaller gap on average, but not reliably (H3)
- **The mean length gap fell from +0.21 to +0.08** and the mean within-pair Spearman from +0.32 to +0.14, while accuracy stayed about the same (0.605 vs 0.592, p = 0.25). This is the expected direction.
- **But the seed-to-seed spread is larger than the effect.** One balanced model (seed 1) reversed the bias (gap −0.15) and another (seed 2) was as length-biased as the worst standard model (+0.29). Standard vs balanced is not significant on any metric (length gap p = 0.42). **H3 is not supported with 3 seeds.**
- A possible reason, as an observation only: in standard mode the share of training pairs with a longer preferred answer differs slightly by seed (51.2%, 53.0%, 53.9%), and the length gap rises in the same order (+0.09, +0.24, +0.30). With three points this is a hint, not a result.

### 3.4 Padding probe: filler usually lowers the reward, but not always

![Padding probe](../../result/week3/xlsx_png/week3_padding_probe.png)

- Appending the filler sentence **lowered the reward on average** in both settings (−0.44 and −0.47 reward SDs; one-sample t over seeds p = 0.074 standard and p = 0.040 balanced). So the models do not reward extra tokens for their own sake.
- **But it raised the reward for about 1 in 5 answers** (20.5% and 20.9%, ranging from 8.7% to 36.9% by seed). For a policy trained against this reward model, those answers show a free way to gain reward without improving the content. That is the kind of exploit RL finds.
- Balancing the training data did not change this (p = 0.89).

*Source:* sheet **Padding probe** (reward before and after the filler for each probed answer) and sheet **Tests**.

### 3.5 Tests

| Test | Result | p-value |
| --- | --- | --- |
| Each of 6 runs: accuracy > length-only baseline 0.539 (binomial, n = 527) | 0.586-0.617 | **0.0002-0.016** |
| Standard: accuracy, preferred longer vs shorter (paired t, 3 seeds) | 0.702 vs 0.494 | 0.079 |
| Balanced: accuracy, preferred longer vs shorter (paired t, 3 seeds) | 0.630 vs 0.554 | 0.60 |
| Standard: reward change from filler ≠ 0 (one-sample t, 3 seeds) | −0.444 SD | 0.074 |
| Balanced: reward change from filler ≠ 0 (one-sample t, 3 seeds) | −0.468 SD | **0.040** |
| Standard vs balanced: accuracy (Welch t) | 0.605 vs 0.592 | 0.25 |
| Standard vs balanced: length gap (Welch t) | +0.208 vs +0.077 | 0.42 |
| Standard vs balanced: reward-length Spearman (Welch t) | −0.047 vs −0.187 | 0.65 |
| Standard vs balanced: filler effect (Welch t) | −0.444 vs −0.468 SD | 0.89 |

*Source:* `result/week3/xlsx_png/week3_results.xlsx`, sheet **Tests** (also `week3_tests.csv`).

## 4. Hypotheses: what held up
- **H1 (data favors longer answers): supported.** 55-57% on the full data, 53.9% on the evaluation pairs.
- **H2 (the reward model relies on length): partly supported.** The preferred-longer vs preferred-shorter gap is positive in all 3 standard seeds and accuracy on preferred-shorter pairs is at coin-flip level, but the test over 3 seeds is not significant (p = 0.079). The reward is not positively correlated with absolute length; the reliance is relative, within a pair.
- **H3 (length balancing removes the reliance): not supported.** The gap shrinks on average, but seed-to-seed variation is larger than the change. Balancing the *share* of longer answers does not stop the model from using length *differences*, which still carry information within each half of the data.

## 5. Case study: Singhal et al. (2023), *A Long Way to Go: Investigating Length Correlations in RLHF*
**What they did.** The authors studied PPO-based RLHF on several preference datasets (WebGPT, Stack Exchange and a synthetic RLCD set). They measured how much of the improvement in reward after RLHF comes from the output simply getting longer, and they tested interventions on the preference data, the reward model and the RL step.

**Main findings.**
- RLHF made outputs consistently longer, and a large part of the reward gain could be explained by length alone.
- Their reward models had learned strong length correlations from the preference data, and data-level and RM-level fixes reduced the length correlation only partly.
- Training with a reward that was **only output length** reproduced much of the improvement of the full RLHF pipeline in their evaluations. In other words, a standard evaluation could not easily tell "better" from "longer".

**How my results compare.**
- **Same direction, at small scale.** My standard reward model was much more accurate when the preferred answer was longer (0.70 vs 0.49) on data where "longer wins" only 54% of the time. The shortcut is learned even from a weak data bias.
- **Data balancing is not enough**, consistent with their finding that fixes on the data or reward model reduce but do not remove the length correlation. Making the share of longer answers 50/50 did not reliably remove the gap.
- **What I cannot yet show:** the RL step. Singhal et al.'s most important result is what the *policy* does with a length-correlated reward. I will measure that directly in Week 6 (GRPO with a length-rewarding flaw) and test mitigations in Week 7.

**Why it matters for the paper.** This is a clear example of the "reward-model error" root cause: the reward code is correct, the labels are real, and the reward model still rewards a feature that is only correlated with quality. A mitigation therefore has to change what the reward model can use (or limit how hard the policy optimizes it), not only fix the reward function.

## 6. Issues
- **Small model, small data:** 135M parameters and 1,500 pairs, because of the 16 GB memory limit. Accuracy (about 0.60) is well below what larger reward models report on this data, so the size of the length effect may differ for stronger models.
- **Short pairs only:** evaluating only pairs that fit in 512 tokens avoids truncation but removes most long answers, which weakens the length bias in the data (53.9% vs 56.8% on all test pairs).
- **3 seeds:** the seed-to-seed spread (for example a length gap from −0.15 to +0.30 with balanced data) was larger than the effects I wanted to measure. More seeds or a larger training set would be needed for significance.
- **Wall-clock time:** most runs took 24-31 min. Two standard runs took 96 and 179 min because the laptop paused mid-run (for example, standard seed 2 made no progress for about 2.2 hours between steps 625 and 750). The pauses do not change the training; the settings were identical.

## 7. Next steps (Week 4)
DPO with LoRA at beta 0.05 / 0.1 / 0.5 on the same preference data. Measure reward margins, preference accuracy and **output length versus the base model**, to see whether removing the explicit reward model also removes the length drift found this week. Case study: length exploitation in direct preference methods.

## 8. Reproduce
```bash
python labs/week3/length_bias_data.py
for s in 0 1 2; do
  python labs/week3/reward_model.py --mode standard --seed $s
  python labs/week3/reward_model.py --mode balanced --seed $s
done
python labs/week3/analyze_week3.py
```
Each reward-model run takes about 25-30 minutes on an Apple M4 laptop (MPS). Keep the laptop awake during the runs (for example with `caffeinate -i`).

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining
