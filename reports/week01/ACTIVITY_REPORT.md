# Kickoff Report – Week 1

**Student:** Abhishek Deshmukh · **Mentor:** Dr. Dong Si · **Due:** Mon Oct 12, 2026, 11:59 pm
**Topic:** Kickoff: plan, environment setup, reading roadmap

## 1. Goal
Set up the project, the development environment and the repository, and plan the 9-week schedule.

## 2. Work completed
- Created the GitHub repository (`AbhiD1307/rl-llm-posttraining`) with a clear layout: `labs/`, `reports/`, `docs/`, `results/`.
- Wrote the README with a scope note (public data only, no iCare data).
- Set up a Python virtual environment and `requirements.txt` (torch, gymnasium, numpy, matplotlib).
- Added `labs/00_check_env.py` to verify the setup. Result: **Environment READY**. Python 3.13, torch 2.14, gymnasium 1.4, Apple Silicon (MPS available).
- Wrote `labs/01_reinforce_cartpole.py` (REINFORCE with an optional baseline) and ran a `--quick` smoke test (50 episodes, seed 0).
- Updated the project proposal (`docs/`).

### Smoke-test result (CartPole-v1, 50 episodes)

| Variant | Avg return, episodes 1-25 | Avg return, episodes 26-50 |
| --- | --- | --- |
| With baseline (normalized returns) | 43.6 | **83.0** |
| No baseline | 20.7 | 55.4 |

A random policy scores about 22, so both versions are learning. The baseline
version improves faster, which matches the theory that a baseline lowers
gradient variance. This uses one seed and 50 episodes, so it only checks that
the code works. The full comparison (500 episodes, several seeds) is planned
for Week 2. Raw returns are saved in `results/01_reinforce_*.json`.

## 3. Plan (summary)
| Week | Focus |
| --- | --- |
| 2 (Oct 19) | RL foundations, policy gradients, PPO; paper proposal |
| 3 (Oct 26) | Reward models and preference learning |
| 4 (Nov 2) | DPO, KTO, ORPO |
| 5 (Nov 9) | GRPO and verifiable rewards; annotated bibliography |
| 6 (Nov 16) | Reward hacking and Goodhart's law |
| 7 (Nov 23) | Mitigations; full paper draft |
| 8 (Nov 30) | Evaluation, sycophancy, emerging trends |
| 9 (Dec 7) | Final paper and code |

## 4. Reading roadmap
- Sutton & Barto, *Reinforcement Learning: An Introduction*, ch. 13 (policy gradient)
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Ouyang et al. (2022), *Training language models to follow instructions with human feedback*
- Rafailov et al. (2023), *Direct Preference Optimization*
- Amodei et al. (2016), *Concrete Problems in AI Safety*

## 5. Issues
- The virtual environment was empty at first, so `00_check_env.py` reported missing packages. Running `pip install -r requirements.txt` fixed this.
- Labs 03-07 (reward model, DPO, GRPO) will need a GPU. I plan to use free Google Colab (T4) and keep the models small (~0.5B parameters).

## 6. Next steps (Week 2)
Run the full REINFORCE lab (with and without baseline, several seeds), add the PPO comparison and learning-curve plots, write the Week 2 Learning Document, and submit the research paper proposal.

Questions for Dr. Si:
1. Is Colab enough for the GPU labs, or is there a department GPU I could use?
2. Is the planned scope for the final paper (a reward-hacking experiment on GSM8K with GRPO, plus mitigations) appropriate?

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining
