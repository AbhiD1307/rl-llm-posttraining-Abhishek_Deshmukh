# Kickoff Report – Week 1

**Student:** Abhishek Deshmukh · **Mentor:** Dr. Dong Si · **Due:** Mon Oct 12, 2026, 11:59 pm

**Topic:** Kickoff: plan, environment setup, reading roadmap

## 1. Goal
Set up the project, the development environment and the repository, and plan the 9-week schedule.

## 2. Work completed
- Created the GitHub repository (`AbhiD1307/rl-llm-posttraining`) organized by week: code in `labs/week1/`, reports in `report/week1/` (PDF), results in `result/week1/`.
- Wrote the README with a scope note (public data only, no iCare data).
- Set up a Python virtual environment and `requirements.txt` (torch, gymnasium, numpy, matplotlib, pandas, scipy, openpyxl).
- Added `labs/week1/env.py` to verify the setup. Result: **Environment READY**. Python 3.13, torch 2.14, gymnasium 1.4, Apple Silicon (MPS available).
- Wrote `labs/week1/reinforce_cartpole.py` (REINFORCE with an optional baseline) and ran a `--quick` smoke test (50 episodes) for 5 seeds (0-4), with and without the baseline: 10 runs in total.
- Wrote `labs/week1/analyze_week1.py`: measures a random-policy reference (100 episodes), summarizes each run, runs a paired t-test over seeds, and exports an Excel workbook, a CSV and a learning-curve plot.
- Updated the project proposal (sent with this report).

### Smoke-test results (CartPole-v1, 50 episodes per run, 5 seeds)

Mean over 5 seeds (full numbers in `result/week1/xlsx_png/week1_results.xlsx`):

| Variant | Avg return, eps 1-25 | Avg return, eps 26-50 | Std over seeds (eps 26-50) | Best episode |
| --- | --- | --- | --- | --- |
| With baseline (normalized returns) | 28.9 | **67.9** | 71.1 | 500 |
| No baseline | 27.3 | 52.9 | 21.1 | 165 |
| Random policy (100 episodes, measured) | – | 23.7 | 12.3 | 63 |

*Source:* `result/week1/xlsx_png/week1_results.xlsx`, sheet **Summary** (computed from the 10 raw run files in `result/week1/json/`).

Per seed, average return over episodes 26-50:

| Seed | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| With baseline | 83.0 | 9.8 | 9.4 | **182.0** | 55.4 |
| No baseline | 55.4 | 59.0 | 40.4 | 26.8 | **82.8** |

*Source:* `result/week1/xlsx_png/week1_results.xlsx`, sheet **Per run**, column `avg_second_half`. Each value is the mean of
episodes 26-50 in `result/week1/json/01_reinforce_<variant>_seed<N>.json`; the episode-by-episode
returns are in sheet **Episode returns** and `result/week1/xlsx_png/week1_episode_returns.csv`.

Paired comparison over the 5 seeds: the baseline is better in 2 of 5 seeds, with a
mean difference of +15.0 return. This is not statistically significant
(paired t = 0.40, p = 0.71). *Source:* `result/week1/xlsx_png/week1_results.xlsx`, sheet **Baseline test**.

![Learning curves](../../result/week1/xlsx_png/week1_learning_curves.png)

**What the results show**
1. **The code works.** 8 of 10 runs beat the random policy (23.7) by episode 50,
   and one baseline run reached the maximum return of 500.
2. **One seed was misleading.** With seed 0 alone, the baseline looked clearly
   better (83.0 vs 55.4). Over 5 seeds the gap is small and not significant.
   Lesson for the rest of the study: report several seeds and the spread, never one run.
3. **The baseline version is high-variance in this setup.** Its spread over seeds
   is about 3x larger (std 71.1 vs 21.1). In 2 seeds (1 and 2), return fell to
   about 9-10, *below* random. That is the return of always pushing the same way,
   which is consistent with the policy collapsing to one action early.
   A likely cause is per-episode return normalization together with a high
   learning rate (1e-2): every episode produces strong, half-positive and
   half-negative updates, even when nothing useful was learned.
4. **Why this matters for the project.** This collapse is the small-scale
   version of a problem the later methods are built to control: PPO clips each
   update, and PPO/GRPO for LLMs add a KL penalty to a reference model so the
   policy cannot jump too far or collapse. Week 2 will test this directly.

**Limitations:** 50 episodes is a smoke-test length, not a full training run;
5 seeds gives low statistical power. Week 2 runs 500 episodes, more seeds, and
a learning-rate check (1e-2 vs 1e-3), and adds PPO.

**Files:** `result/week1/json/01_reinforce_<variant>_seed<N>.json` (raw returns),
`result/week1/xlsx_png/week1_results.xlsx` (sheets: Summary, Baseline test, Per run,
Episode returns, Random policy), `result/week1/xlsx_png/week1_episode_returns.csv`,
`result/week1/xlsx_png/week1_learning_curves.png`.

**Reproduce:**
```bash
for s in 0 1 2 3 4; do
  python labs/week1/reinforce_cartpole.py --quick --seed $s
  python labs/week1/reinforce_cartpole.py --quick --no-baseline --seed $s
done
python labs/week1/analyze_week1.py
```

## 3. Plan and timeline
Work is sent to Dr. Si every Monday by 11:59 pm.

| Week (Monday) | Focus | Deliverables |
| --- | --- | --- |
| 1 (Oct 12) | Kickoff: plan, environment setup, reading roadmap | Kickoff Report, updated proposal, repository link |
| 2 (Oct 19) | RL foundations, policy gradients, PPO | Activity Report (REINFORCE and PPO labs), Learning Document, Final Research Paper Proposal |
| 3 (Oct 26) | RLHF: reward models and preference learning | Activity Report (reward-model lab + case study), Learning Document |
| 4 (Nov 2) | Direct preference methods: DPO, KTO, ORPO | Activity Report (DPO lab + case study), Learning Document |
| 5 (Nov 9) | GRPO and verifiable rewards | Activity Report (GRPO on GSM8K + case study), Learning Document, Annotated Bibliography |
| 6 (Nov 16) | Reward hacking and Goodhart's law | Activity Report (flawed-reward lab + case study), Learning Document |
| 7 (Nov 23) | Mitigations: KL penalty, ensembles, process rewards | Activity Report (mitigation lab + case study), Learning Document, Full Paper Draft |
| 8 (Nov 30) | Evaluating RL-tuned models; sycophancy and emerging trends | Activity Report (evaluation rubric), Learning Document |
| 9 (Dec 7) | Final submission | Final Research Paper and final code repository |

Paper milestones: proposal (Oct 19), annotated bibliography of at least 10 sources (Nov 9), full draft (Nov 23), final paper (Dec 7).

## 4. Reading roadmap
- Sutton & Barto, *Reinforcement Learning: An Introduction*, ch. 13 (policy gradient)
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Ouyang et al. (2022), *Training language models to follow instructions with human feedback*
- Rafailov et al. (2023), *Direct Preference Optimization*
- Amodei et al. (2016), *Concrete Problems in AI Safety*

## 5. Issues
- The virtual environment was empty at first, so `env.py` reported missing packages. Running `pip install -r requirements.txt` fixed this.
- The labs in Weeks 3-7 (reward model, DPO, GRPO) will need a GPU. I plan to use free Google Colab (T4) and keep the models small (~0.5B parameters).

## 6. Next steps (Week 2)
Run the full REINFORCE lab (500 episodes, 10 seeds, learning rate 1e-2 vs 1e-3) to check whether the baseline benefit appears with longer training and whether the collapse in seeds 1-2 is caused by the learning rate; add the PPO comparison and learning-curve plots, write the Week 2 Learning Document, and submit the research paper proposal.

Questions for Dr. Si:
1. Is Colab enough for the GPU labs, or is there a department GPU I could use?
2. Is the planned scope for the final paper (a reward-hacking experiment on GSM8K with GRPO, plus mitigations) appropriate?

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining
