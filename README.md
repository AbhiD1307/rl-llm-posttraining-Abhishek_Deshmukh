# RL for LLM Post-Training: Reward Design and Reward Hacking

CSS 600 Independent Study, Autumn 2026, University of Washington Bothell
Student: Abhishek Deshmukh · Faculty mentor: Dr. Dong Si

Weekly labs for an independent study on reinforcement learning methods for LLM
post-training (REINFORCE, PPO, reward models, DPO, GRPO), with a focus on
reward hacking and how to mitigate it.

**Scope note:** this repository uses only public datasets and small open
models. It contains no iCare data and is separate from my CSS 601 thesis work.

## Current status: Week 1 (Oct 12), kickoff

- `labs/00_check_env.py`: verifies the environment setup
- `labs/01_reinforce_cartpole.py`: REINFORCE baseline, smoke-tested this week (full lab in Week 2)
- `reports/week01/`: Kickoff Report and Learning Document
- `docs/`: project proposal

Work is sent to Dr. Si every Monday by 11:59 pm. Later weeks' code and the
timeline will be added as the semester progresses.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python labs/00_check_env.py
python labs/01_reinforce_cartpole.py --quick
```

## Layout

```
labs/      lab code
reports/   weekly reports (reports/weekNN/)
docs/      proposal
results/   saved metrics
```
