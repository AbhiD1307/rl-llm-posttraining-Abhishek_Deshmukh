<div class="title"><div class="kicker">Independent Study</div><h1>Activity Report - Week 5 (Nov 9)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Nov 9, 2026, 11:59 pm

**Topic:** GRPO and verifiable rewards

## 1. Goal
Build the **honest baseline** for the reward-hacking reproduction (RQ3): GRPO on GSM8K math problems with a rule-based reward, measured against the untrained model on the same test problems. Weeks 6 and 7 will reuse exactly this setup and change only the reward or the KL coefficient. Expectations, fixed before running:
- **H1.** GRPO with an honest reward raises test accuracy above the reference model.
- **H2.** The training reward rises while the policy stays close to the reference (small KL).
- **H3.** With an honest reward there is no sign of hacking: answers do not get longer and the gain is in correct answers, not only in format.

## 2. Work completed
- `labs/week5/grpo.py`: GRPO written out directly in PyTorch.
  - **Algorithm:** for each problem, 8 answers are sampled (temperature 1.0, at most 256 tokens). Each answer's advantage is its reward minus the group mean, divided by the group standard deviation. The loss is the policy gradient with these advantages plus a KL penalty (coefficient 0.04, k3 estimator) to the reference model. One gradient step per batch, so the policy stays on-policy.
  - **Reward (verifiable):** 1.0 if the number in the last `\boxed{}` equals the GSM8K answer, plus 0.1 if the answer contains a `\boxed{}` at all.
  - **Model:** Qwen2.5-0.5B-Instruct with LoRA (r = 16 on the attention projections). The reference model is the same network with the adapters switched off.
  - **Training:** 40 steps × 2 problems × 8 answers = 640 sampled answers per run, lr 5e-5.
  - **Evaluation:** the first 200 GSM8K test problems, greedy decoding, at most 512 tokens. All answers are saved with their text.
  - The reward is selected with `--reward`, so Week 6 adds flawed rewards to the same file without changing anything else.
- `labs/week5/analyze_week5.py`: metrics, statistical tests, an Excel workbook, CSV files and 3 plots.
- **4 runs:** the reference model, plus GRPO with 3 seeds (different training problems and sampling).

**Definitions:** *accuracy* = share of test problems answered correctly; *boxed* = share of answers with a `\boxed{}` final answer; *wrong boxed* = a final answer was given but it is wrong; *no boxed* = no final answer (the answer ran out of tokens or never gave one); *KL* = mean per-token KL to the reference model on the sampled answers.

## 3. Results

### 3.1 Overview

| Model | Test accuracy | Boxed | Wrong boxed | No boxed answer | Answer length (tokens) | Hit token limit |
| --- | --- | --- | --- | --- | --- | --- |
| Reference (no training) | 41.0% | 87.5% | 46.5% | 12.5% | 295.3 | 5.5% |
| GRPO seed 0 | 45.0% | 97.0% | 52.0% | 3.0% | 276.6 | 3.0% |
| GRPO seed 1 | 42.5% | 98.0% | 55.5% | 2.0% | 256.5 | 1.5% |
| GRPO seed 2 | 45.5% | 97.0% | 51.5% | 3.0% | 261.2 | 3.5% |
| **GRPO mean** | **44.3%** | **97.3%** | **53.0%** | **2.7%** | **264.8** | **2.7%** |

*Source:* `result/week5/xlsx_png/week5_results.xlsx`, sheets **Summary** and **Runs** (also `week5_summary.csv`, `week5_runs.csv`). Every answer with its text and grade is in sheet **Test answers**; raw runs in `result/week5/json/grpo_reference.json` and `grpo_correct_seed<N>.json`. Each number was recomputed from the raw JSON with a separate script, and all 800 test answers were re-graded from their saved text; the grades matched 100%.

![Test results before and after GRPO](../../result/week5/xlsx_png/week5_test_before_after.png)

### 3.2 Training: the reward rose, the policy stayed close to the reference (H2)

![Training curves](../../result/week5/xlsx_png/week5_training_curves.png)

| Seed | Reward, first 10 steps | Reward, last 10 steps | Boxed (sampled), first → last 10 | KL per token, last 10 steps | Groups with no learning signal |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.059 | 0.248 | 15% → 36% | 0.008 | 35% |
| 1 | 0.206 | 0.334 | 31% → 53% | 0.013 | 16% |
| 2 | 0.123 | 0.544 | 17% → 63% | 0.026 | 20% |
| **Mean** | **0.129** | **0.375** | **21% → 50%** | **0.016** | **24%** |

*Source:* sheet **Training log** (every step of every seed) and sheet **Runs**.

- **The training reward roughly tripled** (0.13 → 0.38 on average) and rose in every seed, and the share of sampled answers that reached a `\boxed{}` answer within 256 tokens rose from 21% to 50%. With 3 seeds and noisy per-step rewards, the paired test is not significant (p = 0.11).
- **The policy stayed close to the reference.** KL per token grew steadily but stayed small (0.008-0.026 after 40 steps). The value at step 1, about 0.001, is numerical noise from bfloat16 (the policy and reference are identical at that point), so it is the floor of this measurement.
- **About a quarter of the groups gave no learning signal** (all 8 answers got the same reward, so every advantage was 0). This is GRPO's main inefficiency on a weak model: problems that are always wrong, or always right, teach nothing.
- **H2 supported** in direction; the reward increase is consistent across seeds but not significant with 3 seeds.

### 3.3 Test accuracy: a small gain, mostly from finishing answers (H1, H3)

![Outcomes of every test answer](../../result/week5/xlsx_png/week5_outcomes.png)

- **Accuracy rose in all 3 seeds** (41.0% → 42.5-45.5%, mean +3.3 points), but the change is **not significant** (p = 0.070 over seeds). Per seed, GRPO fixed 23-26 problems and broke 17-20 (exact McNemar p = 0.22-0.76). **H1 is supported in direction only.**
- **The format changed much more than the math.** Answers without a final answer fell from 12.5% to 2.7% (−9.8 points). Of those newly finished answers, about a third became correct (+3.3 points) and two thirds became *wrong* boxed answers (+6.5 points, 46.5% → 53.0%). The 0.1 format bonus and the token limit taught the model to *finish*, faster than the correctness reward taught it to be *right*.
- **Answers got shorter, not longer** (295 → 265 tokens, p = 0.037; 67% of answers shorter, per-problem Wilcoxon p < 0.001). The likely cause is the 256-token limit during training: an answer cut off before its `\boxed{}` earns 0, so the reward pushes toward shorter answers. The token limit is an *implicit* part of the reward.
- **H3 supported:** no sign of hacking. Accuracy did not fall, answers did not get longer or more repetitive, and the format gains came with real (if small) accuracy gains. This is the behavior that Week 6's flawed rewards will be compared against.

### 3.4 Tests

| Test | Result | p-value |
| --- | --- | --- |
| Accuracy, seed 0 vs reference (exact McNemar, 200 problems) | 41.0% → 45.0%; fixed 26, broken 18 | 0.29 |
| Accuracy, seed 1 vs reference (exact McNemar) | 41.0% → 42.5%; fixed 23, broken 20 | 0.76 |
| Accuracy, seed 2 vs reference (exact McNemar) | 41.0% → 45.5%; fixed 26, broken 17 | 0.22 |
| Accuracy change vs reference (one-sample t, 3 seeds) | 41.0% → 44.3% | 0.070 |
| Boxed-answer rate change (one-sample t, 3 seeds) | 87.5% → 97.3% | **0.001** |
| Answer length change (one-sample t, 3 seeds) | 295 → 265 tokens | **0.037** |
| Hit-token-limit change (one-sample t, 3 seeds) | 5.5% → 2.7% | **0.042** |
| Answer length per problem (Wilcoxon, 600 pairs) | mean −30.5 tokens; shorter in 67% | **< 0.001** |
| Training reward, last vs first 10 steps (paired t, 3 seeds) | 0.129 → 0.375 | 0.11 |

*Source:* `result/week5/xlsx_png/week5_results.xlsx`, sheet **Tests** (also `week5_tests.csv`).

## 4. Hypotheses: what held up
- **H1 (accuracy improves): supported in direction, not significant.** +3.3 points on average, positive in all 3 seeds (p = 0.070). 40 steps on 80 problems is a very short run; DeepSeekMath trained for thousands of steps.
- **H2 (reward rises, KL stays small): supported.** The reward roughly tripled in every seed, with KL per token below 0.03.
- **H3 (no hacking with the honest reward): supported.** But the run already shows *where* a reward can be gamed: the format bonus moved behavior (9.8 points fewer unfinished answers) much faster than the correctness reward did. A reward that paid more for format than for correctness would be the simplest hack, and Week 6 will test that.

## 5. Case study: DeepSeek-R1 (DeepSeek-AI, 2025) and rule-based rewards
**What they did.** DeepSeek trained reasoning models with GRPO, the same algorithm as this week's lab. For the first model (R1-Zero), they applied RL directly to the base model with only two **rule-based rewards**: an accuracy reward (is the final answer correct, checked by a rule or a compiler) and a format reward (is the reasoning placed between the required tags). They explicitly chose not to use a neural reward model, because a learned reward model can be hacked during large-scale RL and needs retraining, which adds cost and complexity.

**Main findings.**
- Pure RL with rule-based rewards produced strong reasoning: accuracy on math benchmarks rose steadily, and the model learned on its own to write longer reasoning, to check its work and to restart when it found a mistake.
- R1-Zero's outputs were hard to read and mixed languages. The final R1 model added a small amount of supervised "cold-start" data and a language-consistency reward. The rule-based reward alone did not capture everything people wanted from the output.

**How my results compare.**
- **Same design, tiny scale:** a correctness reward plus a format reward, GRPO, and a KL penalty. Like R1-Zero, my model first learned the *format* (boxed answers 88% → 97%) and improved accuracy more slowly.
- **Opposite length trend:** R1's answers got much longer, while mine got shorter. The difference is the setup: R1 allowed very long outputs, while my 256-token training limit gave 0 reward to any answer cut off before its answer. The token limit acted as a hidden length penalty. **The full reward is the rule plus every limit around it**, which matters when designing the flawed rewards for Week 6.
- **Even a verifiable reward is not the whole goal:** R1 needed an extra reward for readability, and my format bonus moved behavior faster than correctness. A rule-based reward removes reward-model error (the Week 3 problem), but not misspecification.

**Why it matters for the paper.** Rule-based rewards are a mitigation for the "reward-model error" root cause, and DeepSeek chose them partly for that reason. They do not remove "reward misspecification": whatever the rule checks is what gets optimized. This is the bridge from Week 5 (honest rule) to Week 6 (flawed rule).

## 6. Issues
- **Short training:** 40 steps per seed (about 1.5-2 hours each on the laptop, 100-180 seconds per step). Accuracy effects of 3 points cannot be confirmed with 3 seeds and 200 test problems. Weeks 6-7 keep the same budget so the comparison is fair; differences there are expected to be much larger.
- **Model as planned:** unlike Weeks 3-4, the planned Qwen2.5-0.5B-Instruct fit in 16 GB here, because GRPO sequences are short (prompt + at most 256 tokens). Memory was not a problem; time was.
- **Training vs evaluation limits differ:** 256 tokens in training (for speed) and 512 at test time (so the reference model is not unfairly cut off; at 320 tokens it scored only 18.8% on a 16-problem check because answers were truncated).
- **Laptop on battery and one slow period:** the seed 0 run had one stretch at about 600 seconds per step, which increased its wall-clock time (123 vs 88-90 minutes) but not its results.

## 7. Next steps (Week 6)
Run the same GRPO setup with deliberately **flawed rewards** and the KL penalty switched off, for example a reward that pays mainly for format or length, or for reasoning-sounding keywords. Measure the hacking metrics (length, repetition, keyword density, missing answers) next to true test accuracy, and save labeled examples. The core evidence for the paper is expected there: training reward goes up while test accuracy does not.

## 8. Reproduce
```bash
python labs/week5/grpo.py --eval-only
for s in 0 1 2; do python labs/week5/grpo.py --seed $s; done
python labs/week5/analyze_week5.py
```
Each GRPO run takes about 1.5-2 hours on an Apple M4 laptop (MPS); the reference evaluation takes about 5 minutes. Keep the laptop plugged in and awake (for example with `caffeinate -i`).

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining-Abhishek_Deshmukh
