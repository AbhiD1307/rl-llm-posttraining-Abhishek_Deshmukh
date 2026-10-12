# RL for LLM Post-Training: Reward Design and Reward Hacking

CSS 600 Independent Study, Autumn 2026, University of Washington Bothell
Student: Abhishek Deshmukh · Faculty mentor: Dr. Dong Si

Weekly labs for an independent study on reinforcement learning methods for LLM
post-training (REINFORCE, PPO, reward models, DPO, GRPO), with a focus on
reward hacking and how to mitigate it.

**Scope note:** this repository uses only public datasets (CartPole, GSM8K,
public preference data) and small open models. It contains no iCare data,
no mental-health tasks, and is separate from my CSS 601 thesis work.

## Labs

Work is sent to Dr. Si every other Wednesday (check-ins).

| Check-in | Lab | What it does |
| --- | --- | --- |
| Oct 28 | `labs/01_reinforce_cartpole.py` | REINFORCE from scratch on CartPole |
| Oct 28 | `labs/02_ppo_cartpole.py` | PPO with stable-baselines3, compared to REINFORCE |
| Oct 28 | `labs/03_reward_model.py` | Train a Bradley-Terry reward model on preference pairs |
| Nov 11 | `labs/04_dpo.py` | DPO fine-tune of a 0.5B model |
| Nov 11 | `labs/05_grpo_gsm8k.py` | GRPO on GSM8K with a correctness reward |
| Nov 25 | `labs/06_reward_hacking.py` | GRPO with a deliberately flawed reward, to observe hacking |
| Nov 25 | `labs/07_mitigation.py` | Same setup with KL penalty + robust reward, compared to the hacking run |
| Dec 9 | `labs/08_eval_rubric.py` | Score outputs with a rubric and measure rater agreement |

Shared reward functions live in `labs/rewards.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
wandb login          # optional, for experiment tracking
```

Labs 01-02 run on CPU. Labs 03-07 need a GPU (a free Google Colab T4 works
for the default small settings). Every lab has a `--quick` flag for a short
smoke-test run.

```bash
python labs/01_reinforce_cartpole.py --episodes 500
python labs/05_grpo_gsm8k.py --quick
```

## Repository layout

```
labs/        weekly lab code
reports/     weekly Activity Reports and Learning Documents (templates in reports/templates)
paper/       final research paper: proposal, bibliography, drafts
results/     saved metrics and sample outputs (large checkpoints are git-ignored)
```

## Deliverables

Each week: an Activity Report and a Learning Document in `reports/weekNN/`,
sent in pairs at each bi-weekly Wednesday check-in.
Paper milestones: proposal (Oct 14), annotated bibliography (Nov 11),
full draft (Nov 25), final paper (Dec 9).
