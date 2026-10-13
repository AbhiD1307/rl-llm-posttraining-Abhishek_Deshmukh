# Week 1 (Oct 12): Kickoff, environment setup, REINFORCE smoke test

| Folder | Contents |
| --- | --- |
| `labs/week1/code/` | the scripts below |
| `report/week1_report/` | Kickoff Report and Learning Document (Markdown + PDF), timeline plan PDF |
| `result/week1_result/` | everything the scripts produce |

| Script | What it does | Output (in `result/week1_result/`) |
| --- | --- | --- |
| `00_check_env.py` | Checks that every package is installed and that CartPole loads | prints `Environment READY` |
| `01_reinforce_cartpole.py` | REINFORCE from scratch on CartPole, with or without a baseline | `01_reinforce_<variant>_seed<N>.json` |
| `analyze_week1.py` | Random-policy reference, per-run summary, paired t-test over seeds | `week1_results.xlsx`, `week1_episode_returns.csv`, `week1_learning_curves.png` |

Run from the repository root (the scripts locate `result/week1_result/` themselves, so any folder works):

```bash
python labs/week1/code/00_check_env.py
for s in 0 1 2 3 4; do
  python labs/week1/code/01_reinforce_cartpole.py --quick --seed $s
  python labs/week1/code/01_reinforce_cartpole.py --quick --no-baseline --seed $s
done
python labs/week1/code/analyze_week1.py
```

Runs on CPU in about a minute. Results and discussion: `report/week1_report/ACTIVITY_REPORT.md`.
