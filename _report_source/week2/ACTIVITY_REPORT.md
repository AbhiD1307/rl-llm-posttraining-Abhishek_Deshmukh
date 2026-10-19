<div class="title"><div class="kicker">Independent Study</div><h1>Activity Report - Week 2 (Oct 19)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Oct 19, 2026, 11:59 pm

**Topic:** RL foundations, policy gradients, and PPO

## 1. Goal
Run the full REINFORCE lab and a PPO lab on CartPole, and test the two hypotheses set in Week 1:
- **H1.** The Week 1 collapse is mostly caused by the high learning rate (1e-2).
- **H2.** PPO's clipping gives fewer collapsed runs than REINFORCE.

## 2. Work completed
- `labs/week2/reinforce_cartpole.py`: the Week 1 REINFORCE algorithm, unchanged, run for 500 episodes, now also logging the policy's **entropy** each episode. Check: with 50 episodes it reproduces the Week 1 returns exactly.
- `labs/week2/ppo_cartpole.py`: PPO (stable-baselines3, default settings) for 100,000 environment steps, logging PPO's own diagnostics after every update (**clip fraction**, **approximate KL**, entropy) and a 20-episode evaluation at the end.
- `labs/week2/analyze_week2.py`: summary tables, statistical tests, an Excel workbook, CSV files and 3 plots.
- **70 runs in total:** REINFORCE {with, without baseline} × {lr 1e-2, 1e-3} × 10 seeds = 40 runs; PPO {clip 0.1, 0.2, 0.4} × 10 seeds = 30 runs.

**Definitions, fixed before looking at the results:** *solved* = the 20-episode moving average reaches 475 (the official CartPole-v1 threshold); *ended solved* = the last 20 episodes average at least 475; *collapsed* = the last 50 episodes average below the random policy (23.7); *entropy* runs from 0.693 (fully random) to 0 (always the same action).

## 3. Results

### 3.1 Overview

| Method | Setting | Avg return, last 50 eps | Std over seeds | Reached solved | Ended solved | Collapsed |
| --- | --- | --- | --- | --- | --- | --- |
| REINFORCE | with baseline, lr 1e-2 | 222.3 | 237.4 | 5/10 | 4/10 | **4/10** |
| REINFORCE | no baseline, lr 1e-2 | 196.6 | 143.0 | 5/10 | 2/10 | 0/10 |
| REINFORCE | with baseline, lr 1e-3 | **360.7** | 55.1 | 0/10 | 0/10 | 0/10 |
| REINFORCE | no baseline, lr 1e-3 | 286.4 | 100.8 | 0/10 | 0/10 | 0/10 |
| PPO | clip 0.1 | **500.0** | 0.0 | 10/10 | 10/10 | 0/10 |
| PPO | clip 0.2 | **500.0** | 0.0 | 10/10 | 10/10 | 0/10 |
| PPO | clip 0.4 | **500.0** | 0.0 | 10/10 | 10/10 | 0/10 |
| Random policy | 100 episodes | 23.7 | 12.3 | – | – | – |

*Source:* `result/week2/xlsx_png/week2_results.xlsx`, sheet **Summary** (also `result/week2/xlsx_png/week2_summary.csv`). Per-run values: sheets **REINFORCE runs** and **PPO runs**.

![REINFORCE learning curves](../../result/week2/xlsx_png/week2_reinforce_curves.png)

### 3.2 REINFORCE: the learning rate decides between "fast but unstable" and "slow but steady"

Average return over the last 50 episodes, per seed:

| Setting | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| with baseline, lr 1e-2 | 492 | 106 | **9** | 500 | 494 | **9** | 100 | 493 | **9** | **9** |
| no baseline, lr 1e-2 | 112 | 101 | 269 | 25 | 67 | 112 | 303 | 207 | 500 | 269 |
| with baseline, lr 1e-3 | 400 | 323 | 432 | 408 | 313 | 295 | 274 | 411 | 377 | 374 |
| no baseline, lr 1e-3 | 269 | 342 | 394 | 167 | 238 | 263 | 195 | 437 | 161 | 398 |

*Source:* `result/week2/xlsx_png/week2_results.xlsx`, sheet **REINFORCE runs**, column `avg_last_50` (each value is the mean of the last 50 entries in `result/week2/json/reinforce_<variant>_lr<lr>_seed<N>.json`).

- **At lr 1e-2, outcomes split.** With the baseline, 4 runs solved the task and stayed there, while 4 runs collapsed to a return of about 9. Nothing in between was stable: 4 of the 10 runs that reached "solved" fell back later (for example, no baseline seed 3 reached 475 and ended at 25).
- **At lr 1e-3, every run improved steadily and none collapsed,** but none reached 475 within 500 episodes. The policies are still exploring (entropy 0.55), so they are slower, not stuck.
- **The baseline helps once the learning rate is reasonable.** At lr 1e-3, the baseline improved the final return in 7 of 10 seeds (360.7 vs 286.4; paired t = 2.45, **p = 0.037**). At lr 1e-2 there was no difference (p = 0.82), which explains the Week 1 result: at that learning rate, update noise hides the baseline's effect.

### 3.3 The collapse, measured directly

![Entropy vs return](../../result/week2/xlsx_png/week2_entropy_vs_return.png)

All 4 collapsed runs (with baseline, lr 1e-2, seeds 2, 5, 8, 9) have entropy **0.000-0.003** and a return of **about 9.4**. That is the return of always pushing the cart the same way. In Week 1 I could only say the result was *consistent with* a collapse; the entropy log now shows it directly: the policy became deterministic on a bad action and, with no exploration left, never recovered. One run that looked collapsed in Week 1 (seed 1, entropy 0.06 at episode 50) did recover by episode 500 (return 106, entropy 0.31), so collapse is common at this learning rate but not always permanent.

*Source:* `result/week2/xlsx_png/week2_results.xlsx`, sheets **REINFORCE runs** (`entropy_last_50`, `collapsed`) and **REINFORCE entropy** (entropy for every episode of every run).

### 3.4 PPO: every run solved the task, and the clip range controls the step size

![REINFORCE vs PPO](../../result/week2/xlsx_png/week2_reinforce_vs_ppo.png)

| PPO clip range | Median env steps to solve (range) | Mean clip fraction | Mean approx. KL per update | Max approx. KL |
| --- | --- | --- | --- | --- |
| 0.1 | 39,067 (33,956 - 41,242) | 0.075 | 0.0017 | 0.0060 |
| 0.2 | 31,688 (27,463 - 36,929) | 0.045 | 0.0050 | 0.0175 |
| 0.4 | 32,000 (27,988 - 39,636) | 0.037 | 0.0188 | 0.0744 |

*Source:* `result/week2/xlsx_png/week2_results.xlsx`, sheets **PPO runs** and **PPO updates** (diagnostics after every update; also `result/week2/xlsx_png/week2_ppo_updates.csv`).

- **All 30 PPO runs solved CartPole and stayed solved** (final evaluation 500.0 in every run), compared with 10 of 40 REINFORCE runs reaching solved and 6 of 40 ending solved (Fisher exact, **p < 0.001**).
- **The clip range works as the theory says.** A wider clip range lets each update move the policy further: the mean KL per update grows about 11x from clip 0.1 to 0.4. A narrow range is clipped more often (7.5% of samples at 0.1 vs 3.7% at 0.4) and learns more slowly: clip 0.1 needed about 23% more steps (39k vs 32k; Kruskal-Wallis, **p = 0.001**). Clip 0.2 and 0.4 were about equally fast.
- **Speed vs stability.** The REINFORCE runs that did solve needed a similar number of steps (median 28k-35k) to PPO. The difference is reliability: PPO solved in every run and never fell back.

### 3.5 Tests

| Test | Result | p-value |
| --- | --- | --- |
| Baseline vs no baseline, lr 1e-2 (paired t, 10 seeds) | +25.8; better in 5/10 | 0.82 |
| Baseline vs no baseline, lr 1e-3 (paired t, 10 seeds) | +74.3; better in 7/10 | **0.037** |
| Collapse, lr 1e-2 vs 1e-3, with baseline (Fisher exact) | 4/10 vs 0/10 | 0.087 |
| Collapse, all REINFORCE vs all PPO (Fisher exact) | 4/40 vs 0/30 | 0.13 |
| Solved, all REINFORCE vs all PPO (Fisher exact) | 10/40 vs 30/30 | **< 0.001** |
| PPO env steps to solve, clip 0.1 / 0.2 / 0.4 (Kruskal-Wallis) | medians 39,067 / 31,688 / 32,000 | **0.001** |

*Source:* `result/week2/xlsx_png/week2_results.xlsx`, sheet **Tests** (also `result/week2/xlsx_png/week2_tests.csv`).

## 4. Hypotheses: what held up
- **H1 (learning rate causes the collapse): supported, but not statistically significant.** All 4 collapses happened at lr 1e-2 and none at 1e-3 (p = 0.087 with 10 seeds per group). The direction is clear and the mechanism (entropy reaching 0) is measured. More seeds would be needed for significance.
- **H2 (PPO collapses less): supported in direction, not significant on collapse alone** (0/30 vs 4/40, p = 0.13). The stronger result is reliability: PPO solved and stayed solved in 30/30 runs, against 6/40 for REINFORCE (p < 0.001).

## 5. Why this matters for the project
The same three mechanisms appear in LLM post-training:
1. **Step size decides stability.** A large policy update can lock the policy into a bad, deterministic behavior. PPO's clip (and the KL penalty used in RLHF and GRPO) limits each step; this week measured that effect directly (KL per update grows with the clip range).
2. **Entropy is an early warning signal.** The collapsed runs were the ones whose entropy reached 0. For LLMs, a sudden entropy drop during RL fine-tuning is a candidate early sign that the model has locked onto one pattern, which can be a reward-hacking pattern. I will log entropy in the GRPO runs (Weeks 5-7).
3. **Several seeds are necessary.** At lr 1e-2, two runs with identical settings ended at 500 and at 9.

## 6. Issues
- REINFORCE at lr 1e-3 had not finished learning after 500 episodes, so it cannot be compared to PPO on final performance, only on stability.
- The PPO runs use stable-baselines3 defaults (2,048 steps per update, 10 epochs, GAE λ = 0.95). REINFORCE and PPO differ in more than clipping (critic, GAE, several epochs per batch), so this lab compares the two methods, not clipping alone.

## 7. Next steps (Week 3)
Train a Bradley-Terry reward model on public preference pairs, measure its preference accuracy, and check whether its reward correlates with response length (a shortcut the policy could later exploit). Case study: length bias in RLHF reward models.

## 8. Reproduce
```bash
for lr in 1e-2 1e-3; do for s in 0 1 2 3 4 5 6 7 8 9; do
  python labs/week2/reinforce_cartpole.py --lr $lr --seed $s
  python labs/week2/reinforce_cartpole.py --lr $lr --seed $s --no-baseline
done; done
for c in 0.1 0.2 0.4; do for s in 0 1 2 3 4 5 6 7 8 9; do
  python labs/week2/ppo_cartpole.py --clip-range $c --seed $s
done; done
python labs/week2/analyze_week2.py
```
All 70 runs take roughly 30 minutes on a laptop CPU when run 8 at a time.

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining
