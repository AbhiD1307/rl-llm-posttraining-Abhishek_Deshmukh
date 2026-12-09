# RL for LLM Post-Training: Reward Design and Reward Hacking

CSS 600 Independent Study, Autumn 2026, University of Washington Bothell
Student: Abhishek Deshmukh · Faculty mentor: Dr. Dong Si

Weekly labs for an independent study on reinforcement learning methods for LLM
post-training (REINFORCE, PPO, reward models, DPO, GRPO), with a focus on
reward hacking and how to mitigate it.

**Scope note:** this repository uses only public datasets and small open
models. It contains no iCare data and is separate from my CSS 601 thesis work.

## Timeline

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
| 9 | Dec 7 | Final submission | Final Research Paper, final code repository | ✅ Completed |

Each completed week has its code in `labs/weekN/`, results in `result/weekN/` and
reports in `report/weekN/`.

## Week 9 final submission

- [Final Research Paper (8-page IEEE conference PDF)](report/week9/Independent%20Study%20Final%20Research%20Paper.pdf)
- [LaTeX source and bibliography](_report_source/week9/paper/)
- [Consolidated results workbook](result/week8/xlsx_png/final_results.xlsx)
- [Final experiment and evaluation scripts](labs/week8/)

The paper reports the reward hacking taxonomy, the PPO/DPO/GRPO comparison, the
GSM8K reward and KL interventions, and the rule-based evaluation. The blinded
human-rating sheet is available, and inter-rater agreement remains unmeasured.

## Weekly results

**Week 1 result:** 8 of 10 short REINFORCE runs beat a random policy (23.7). Over 5 seeds
the baseline was not significantly better (p = 0.71), and 2 baseline runs collapsed.

**Week 2 result (70 runs):** at learning rate 1e-2, REINFORCE outcomes split: 4 of 10
baseline runs collapsed to a deterministic bad policy (entropy 0, return 9). At 1e-3 no run
collapsed and the baseline helped (p = 0.037). PPO solved CartPole in all 30 runs and
stayed solved (vs 6 of 40 REINFORCE runs, p < 0.001); a wider clip range allowed larger
policy updates (about 11x higher KL per update from clip 0.1 to 0.4).
Details: `report/week2/Independent Study_Week-2.pdf`. The Final Research Paper Proposal is
`report/week2/Independent Study Final Research Paper Proposal.pdf`.

**Week 3 result (6 reward models):** in UltraFeedback the longer answer is preferred 55-57% of the
time. A Bradley-Terry reward model (SmolLM2-135M + LoRA) beat the length-only baseline (0.605 vs
0.539, p < 0.02 in every run) but relied on length: 70% accurate when the preferred answer was
longer, 49% when it was shorter. Length-balanced training data shrank the gap on average
(+0.21 to +0.08) but not reliably over 3 seeds (p = 0.42). Appending a content-free filler
sentence raised the reward for about 1 answer in 5.
Details: `report/week3/Independent Study_Week-3.pdf`.

**Week 4 result (DPO, 9 runs + reference model):** beta controls drift: KL from the reference fell
about 10x from beta 0.05 to 0.5 (p = 0.0001). At beta 0.05 and 0.1 answers were on average 22-29 tokens longer
than the reference model's in every seed (length vs beta p = 0.004); at beta 0.5 there was no change.
DPO's implicit reward showed a much smaller length shortcut than the Week 3 reward model (gap
-0.02 to +0.08 vs +0.21), so the length drift came from moving away from the reference, not from ranking.
Details: `report/week4/Independent Study_Week-4.pdf`.

**Week 5 result (GRPO on GSM8K, honest reward, 3 seeds):** with a correctness + format reward,
Qwen2.5-0.5B-Instruct went from 41.0% to 44.3% test accuracy (positive in all 3 seeds, p = 0.070).
Most of the change was format: answers without a final answer fell from 12.5% to 2.7% (boxed rate
p = 0.001), and answers got 30 tokens shorter because of the 256-token training limit. No sign of hacking;
this is the honest baseline for Weeks 6-7. Details: `report/week5/Independent Study_Week-5.pdf`;
Annotated Bibliography: `report/week5/Independent Study Annotated Bibliography.pdf`.

**Week 6 result (reward hacking, 7 runs):** the same GRPO setup with a flawed bonus (brevity or
reasoning keywords, worth up to one correct answer) and no KL penalty. The training reward rose 2-3x
while test accuracy halved (44.3% honest vs about 20%); all 6 flawed runs ended below every honest run
(p = 0.024). The brevity bonus made the model stop reasoning (10-token answers in one seed); the keyword
bonus produced 'Step 1 ... let's verify' answers that often never reached an answer. A long-answer pilot
could not be hacked because its bonus was the same for every sampled answer.
Details: `report/week6/Independent Study_Week-6.pdf`.

**Week 7 result (mitigations for the brevity hack, 3 seeds):** the KL penalty alone (0.04) did not change
the hack at all (20.8% vs 20.7% test accuracy, p = 0.99). Paying the brevity bonus only on correct answers
recovered accuracy (42.8%, honest 44.3%; main effect +22 points, p = 0.007); accuracy with both interventions was 43.0%. Correctness gating recovered about 22 percentage points at both tested KL levels. Details:
`report/week7/Independent Study_Week-7.pdf` (seed 0) and the Week 8 report (all 3 seeds).

**Week 8 result (evaluation, final code):** a 4-criterion rubric on all 4,000 test answers separated hacked
from honest runs (1.99 vs 3.20 of 4, p = 0.024) and found hacking inside correct answers (82% of the
keyword runs' correct answers were flagged for hacking indicators, 0% for honest). Across 19 trained runs with different reward definitions, training reward
and rubric score were negatively correlated (rho = -0.61, p = 0.005). The weekly labs are combined into four
final files in `labs/week8/`, checked against the original results, and all results into
`result/week8/xlsx_png/final_results.xlsx`. Details: `report/week8/Independent Study_Week-8.pdf`;
Full Paper Draft (IEEE conference format): `report/week8/Independent Study Full Paper Draft.pdf`,
LaTeX source in `_report_source/week8/paper/` (`latexmk -pdf paper_draft.tex`).

The plan, research questions and timeline for Weeks 2-9 are in [ROADMAP.md](ROADMAP.md).
Work is sent to Dr. Si every Monday by 11:59 pm.

## Reproduce the results

From the repository root, set up the Python environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Regenerate the consolidated workbook, CSVs, and evaluation plots from the
archived runs with one command. This runs on CPU using the checked-in data.

```bash
python labs/week8/evaluate_all.py
```

The evaluation script writes to `result/week8/` and checks its aggregates against
the weekly CSV files. It reads the blinded rating sheet and computes Cohen's
kappa if completed ratings are present.

### Rerun the main GSM8K experiment

The following block reruns the six primary conditions on seeds 0–2 and writes
fresh JSON files to `outputs/week9-grpo/`. The training script downloads the
public model and dataset on first use. The archived runs used an Apple M4 with
16 GB of memory. Training time and numerical results may vary by device and
dependency version.

```bash
grpo=labs/week8/grpo_reward_hacking.py
run_dir=outputs/week9-grpo
python "$grpo" --eval-only --out "$run_dir"
for seed in 0 1 2; do
  python "$grpo" --reward correct      --kl-coef 0.04 --seed "$seed" --out "$run_dir"
  python "$grpo" --reward short        --kl-coef 0    --seed "$seed" --out "$run_dir"
  python "$grpo" --reward keyword      --kl-coef 0    --seed "$seed" --out "$run_dir"
  python "$grpo" --reward short        --kl-coef 0.04 --seed "$seed" --out "$run_dir"
  python "$grpo" --reward short_robust --kl-coef 0    --seed "$seed" --out "$run_dir"
  python "$grpo" --reward short_robust --kl-coef 0.04 --seed "$seed" --out "$run_dir"
done
python "$grpo" --reward length --kl-coef 0 --seed 0 --out "$run_dir"
```

The CartPole and preference-learning entry points are
[rl_foundations.py](labs/week8/rl_foundations.py) and
[preference_learning.py](labs/week8/preference_learning.py). Both expose
subcommands through `--help`. The weekly labs retain each experiment's original scripts.

### Build the paper

Use a TeX distribution with IEEEtran, BibTeX, and Latexmk. From the repository root:

```bash
(cd _report_source/week9/paper && latexmk -pdf -outdir=../../../outputs/week9-paper paper.tex)
```

## Layout

Each top-level folder has one subfolder per week.

```
labs/
  week1/           env.py, reinforce_cartpole.py, analyze_week1.py
  week2/           reinforce_cartpole.py, ppo_cartpole.py, analyze_week2.py
  week3/           length_bias_data.py, reward_model.py, analyze_week3.py
  week4/           dpo.py, analyze_week4.py
  week5/           grpo.py, analyze_week5.py
  week6/           grpo.py (flawed rewards), analyze_week6.py
  week7/           grpo.py (robust reward), analyze_week7.py
  week8/           FINAL CODE: rl_foundations.py (Wk 1-2), preference_learning.py (Wk 3-4),
                   grpo_reward_hacking.py (Wk 5-7), evaluate_all.py (Wk 8 + all weeks)
result/
  week1/
    json/          10 raw runs (one file per run)
    xlsx_png/      week1_results.xlsx, CSV, learning-curve plot
  week2/
    json/          70 raw runs (one file per run)
    xlsx_png/      week2_results.xlsx, 8 CSV files, 3 plots
  week3/
    json/          data length-bias counts + 6 reward-model runs
    xlsx_png/      week3_results.xlsx, 6 CSV files, 3 plots
  week4/
    json/          reference model + 9 DPO runs
    xlsx_png/      week4_results.xlsx, 6 CSV files, 3 plots
  week5/
    json/          reference model + 3 GRPO runs
    xlsx_png/      week5_results.xlsx, 5 CSV files, 3 plots
  week6/
    json/          7 flawed-reward GRPO runs
    xlsx_png/      week6_results.xlsx, 6 CSV files, 3 plots
  week7/
    json/          mitigation runs (KL penalty, robust reward, both; 3 seeds each)
    xlsx_png/      week7_results.xlsx, 5 CSV files, 3 plots
  week8/
    json/          all_results.json (every run of Weeks 1-7 + rubric), week8_rubric_answers.json
    xlsx_png/      final_results.xlsx (whole study), 6 CSV files, 3 plots
    rating/        blind rating sheet for the human rater
report/
  week1/           Independent Study_Week-1.pdf, Independent Study Timelines.pdf
  week2/           Independent Study_Week-2.pdf, Independent Study Final Research Paper Proposal.pdf,
                   Independent Study Timelines.pdf
  week3/           Independent Study_Week-3.pdf, Independent Study Timelines.pdf
  week4/           Independent Study_Week-4.pdf, Independent Study Timelines.pdf
  week5/           Independent Study_Week-5.pdf, Independent Study Annotated Bibliography.pdf,
                   Independent Study Timelines.pdf
  week6/           Independent Study_Week-6.pdf, Independent Study Timelines.pdf
  week7/           Independent Study_Week-7.pdf, Independent Study Timelines.pdf
  week8/           Independent Study_Week-8.pdf, Independent Study Full Paper Draft.pdf,
                   Independent Study Timelines.pdf
  week9/           Independent Study Final Research Paper.pdf
_report_source/
  make_pdf.py      turns the Markdown sources into the PDFs in report/
  week8/paper/     LaTeX source of the full paper draft
  week9/paper/     LaTeX source of the final IEEE conference paper
  week1/-week8/    Markdown sources of the reports
ROADMAP.md         plan for Weeks 2-9
requirements.txt
```
