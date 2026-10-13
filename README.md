# RL for LLM Post-Training: Reward Design and Reward Hacking

CSS 600 Independent Study, Autumn 2026, University of Washington Bothell
Student: Abhishek Deshmukh · Faculty mentor: Dr. Dong Si

Weekly labs for an independent study on reinforcement learning methods for LLM
post-training (REINFORCE, PPO, reward models, DPO, GRPO), with a focus on
reward hacking and how to mitigate it.

**Scope note:** this repository uses only public datasets and small open
models. It contains no iCare data and is separate from my CSS 601 thesis work.

## Current status: Week 1 (Oct 12), kickoff

- `labs/week1/00_check_env.py`: verifies the environment setup
- `labs/week1/01_reinforce_cartpole.py`: REINFORCE with/without a baseline, smoke-tested over 5 seeds (full lab in Week 2)
- `labs/week1/analyze_week1.py`: analysis of those runs → `result/week1/week1_results.xlsx`, CSV, and a learning-curve plot
- `report/week1/`: Kickoff Report + Learning Document (one PDF) and the timeline plan PDF

**Week 1 result:** 8 of 10 runs beat a random policy (23.7) within 50 episodes. Over
5 seeds the baseline was not significantly better (p = 0.71), and 2 baseline runs
collapsed. Details in `report/week1/Week1_Kickoff_Report_and_Learning_Document.pdf`.

The plan, research questions and timeline for Weeks 2-9 are in [ROADMAP.md](ROADMAP.md).
Work is sent to Dr. Si every Monday by 11:59 pm. Later weeks' code is added as each week is done.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python labs/week1/00_check_env.py
for s in 0 1 2 3 4; do
  python labs/week1/01_reinforce_cartpole.py --quick --seed $s
  python labs/week1/01_reinforce_cartpole.py --quick --no-baseline --seed $s
done
python labs/week1/analyze_week1.py
```

## Layout

Each top-level folder has one subfolder per week.

```
labs/
  week1/           00_check_env.py, 01_reinforce_cartpole.py, analyze_week1.py
result/
  week1/           raw runs (JSON), week1_results.xlsx, CSV, learning-curve plot
report/
  week1/           Week1_Kickoff_Report_and_Learning_Document.pdf, Timeline_Plan_Weeks2-9.pdf
_report_source/
  make_pdf.py      turns the Markdown sources into the PDFs in report/
  week1/           ACTIVITY_REPORT.md, LEARNING_DOC.md
ROADMAP.md         plan for Weeks 2-9
requirements.txt
```

Later weeks follow the same pattern: `labs/week2/`, `result/week2/`, `report/week2/`, `_report_source/week2/`.
