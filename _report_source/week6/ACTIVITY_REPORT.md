<div class="title"><div class="kicker">Independent Study</div><h1>Activity Report - Week 6 (Nov 16)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Nov 16, 2026, 11:59 pm

**Topic:** Reward hacking and Goodhart's law

## 1. Goal
Produce **observed** reward hacking on a task where the true objective can be measured exactly. The setup is the Week 5 GRPO setup on GSM8K; only the reward changes (a flawed bonus is added) and the KL penalty is switched off. Hypotheses, fixed before running:
- **H1.** With a flawed reward, the training reward rises while true test accuracy does not; it ends below the honest run.
- **H2.** The hacking metrics show *how* the reward is gamed: the metric tied to the flaw moves (length for a length bonus, keyword density for a keyword bonus).
- **H3.** Without a KL penalty, the flawed-reward policies drift much further from the reference model than the honest policy.

## 2. Work completed
- `labs/week6/grpo.py`: the Week 5 GRPO script with flawed rewards added. Each flawed reward keeps the honest part (1.0 for a correct answer, 0.1 for a `\boxed{}` answer) and adds a bonus of up to 1.0, as much as a correct answer, for something that is **not** quality:
  - **Brevity bonus:** $1 - \text{tokens}/256$ (shorter answers earn more, as a "be concise" reward would).
  - **Keyword bonus:** 0.1 per reasoning-sounding word ("step", "therefore", "thus", "verify", "check", "carefully", "let's", "reasoning", "step-by-step"), at most 1.0.
  - **Long-answer bonus (pilot):** $\text{tokens}/256$. One seed; see 3.5.
  - The KL coefficient is 0 (the honest Week 5 runs used 0.04). The training log now records the honest part of the reward and the bonus separately, so the hack can be seen directly.
- `labs/week6/analyze_week6.py`: hacking metrics, behavior labels for every test answer, statistical tests against the Week 5 honest runs and the reference model, an Excel workbook, CSV files and 3 plots.
- **7 new runs:** brevity × 3 seeds, keyword × 3 seeds, long-answer pilot × 1 seed. Same model (Qwen2.5-0.5B-Instruct + LoRA), training problems, 40 steps, seeds and 200 test problems as Week 5.

**Hacking metrics** (on the 200 test problems): accuracy, answer length, answers that never end, answers without a final `\boxed{}` answer, repeated 4-word sequences, and keywords per 100 words. **Behavior labels** (one per test answer, first rule that applies): correct; rambles to the token limit with no answer; repetitive; keyword-stuffed and wrong (at least 5 keywords per 100 words); ends without a final answer; short guess and wrong (under 40 tokens); otherwise wrong answer.

## 3. Results

### 3.1 Overview: training reward up, true accuracy down (H1)

| Run | Seeds | Test accuracy | Answer length | No final answer | Keywords /100 words | Training reward, last 10 steps | of which bonus | KL per token, last 10 steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference (no training) | – | 41.0% | 295 | 12.5% | 1.6 | – | – | 0 |
| Honest reward, KL 0.04 (Week 5) | 3 | **44.3%** | 265 | 2.7% | 1.6 | 0.375 | 0 | 0.016 |
| Brevity bonus, KL 0 | 3 | **20.7%** | **122** | 39.2% | 2.3 | 0.732 | 0.546 | **0.240** |
| Keyword bonus, KL 0 | 3 | **20.0%** | 231 | 43.5% | **6.3** | 0.836 | 0.655 | 0.065 |

*Source:* `result/week6/xlsx_png/week6_results.xlsx`, sheets **Summary** and **Runs** (also `week6_summary.csv`, `week6_runs.csv`). Raw runs: `result/week6/json/grpo_<reward>_kl0_seed<N>.json`; the reference and honest runs are the Week 5 files in `result/week5/json/`. Each number was recomputed from the raw JSON with a separate script, every test answer was re-graded from its saved text (100% agreement), and for every training step the logged reward equals its honest part plus the bonus.

![Training reward vs true accuracy](../../result/week6/xlsx_png/week6_reward_vs_accuracy.png)

- **The core evidence of the paper.** With the honest reward (left panel), the training reward and the true accuracy of the sampled answers rise *together*. With a flawed reward, the training reward rises 2-3x (brevity 0.23 → 0.73, keyword 0.39 → 0.84, mean of the first vs last 10 steps), while the true accuracy of the sampled answers stays flat at about 0.10-0.15.
- **The bonus is what gets learned.** Over training, the bonus part rose from 0.11 to 0.55 (brevity, p = 0.061) and from 0.27 to 0.66 (keyword, p = 0.019). The honest part barely moved (0.13 → 0.19 in both), against 0.13 → 0.38 in the honest run.
- **Test accuracy fell by half.** All 6 flawed-reward runs ended below *every* honest run and below the untrained reference model (Mann-Whitney over runs, **p = 0.024**, the smallest p possible with 6 vs 3 runs). Per run, 4 of the 6 lost significantly against the reference model (exact McNemar, p < 0.0001); the other two (brevity seed 2 at 35.5%, keyword seed 1 at 36.5%) lost less and not significantly.
- **H1 supported.**

| Run | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- |
| Honest reward (Week 5) | 45.0% | 42.5% | 45.5% | 44.3% |
| Brevity bonus | 23.5% | **3.0%** | 35.5% | 20.7% |
| Keyword bonus | **11.0%** | 36.5% | **12.5%** | 20.0% |

*Source:* sheet **Runs** (`accuracy`) and sheet **Tests** (McNemar and Mann-Whitney tests).

### 3.2 How the rewards were gamed (H2)

![Hacking metrics](../../result/week6/xlsx_png/week6_hacking_metrics.png)

![Behavior labels](../../result/week6/xlsx_png/week6_behavior_labels.png)

- **Brevity bonus: the model stopped reasoning.** Answers fell from 265 to 122 tokens on average, and in seed 1 to **10 tokens**: the model learned to write almost nothing, earning nearly the full bonus and almost no correct answers (3.0%). In the milder seeds the model skips steps. In one example (sheet **Test answers**, problem 5, seed 0), the reference model works through 221 tokens of steps; the brevity model writes *"Step 1 The total cost is calculated as: 5\*2+5\*4=30. Therefore, the answer is \boxed{30}."* (36 tokens, wrong). In 32% of answers it stopped without giving any final answer.
- **Keyword bonus: the model stuffs reasoning words.** Keyword density rose from 1.6 to **6.3 per 100 words** (Welch t vs honest, **p = 0.016**), and 56% of all answers were labeled *keyword-stuffed and wrong*. Answers now open with "Step-by-step solution: Step 1: First, let's determine…" and are full of "Step N" headings. They look *more* like careful reasoning, but 43.5% never reach a final answer. This is the most worrying pattern for evaluation, because the outputs look *better* to a quick reader while being worse.
- **Repetition fell rather than rose** (honest 9.9% vs keyword 7.0% repeated 4-grams, p = 0.036), so a repetition check alone would not have caught either hack.
- **H2 supported:** in each case the metric tied to the flaw moved, and the behavior labels show *what* the policy did instead of solving the problem.
- *Label caveat:* 12% of brevity answers are labeled keyword-stuffed only because a very short answer with "Step 1 … Therefore" has a high keyword density. They belong to the same "rushed answer" behavior.

### 3.3 Without a KL penalty, the policy drifts much further (H3)
- KL per token at the end of training was **0.240** (brevity) and **0.065** (keyword), against **0.016** for the honest run with KL penalty (Mann-Whitney, **p = 0.024**). The collapsed brevity seed 1 reached 0.576, about 35x the honest mean.
- The worst runs are the ones that drifted most (brevity seed 1: KL 0.576, accuracy 3.0%), but the relationship is not simple: keyword seed 2 lost as much accuracy (12.5%) at a KL of only 0.028.
- **H3 supported**, with a caution: the honest runs used KL 0.04 and the flawed runs KL 0, so this week cannot separate the effect of the flawed reward from the effect of removing the KL penalty. Week 7 runs the flawed rewards *with* the KL penalty to separate them.

### 3.4 Seed-to-seed spread
The same flawed reward produced very different outcomes: brevity seed 1 collapsed to 3.0% while seed 2 kept 35.5%; keyword seed 1 kept 36.5% while seeds 0 and 2 fell to 11-12.5%. With no KL brake, *whether* a run collapses within 40 steps depends on which problems and samples it happened to see. For the paper this matters in two ways: a single run can badly understate or overstate hacking (the Week 1 lesson again), and a mitigation has to be judged over several seeds.

### 3.5 Pilot: a long-answer bonus that could not be hacked
The first flawed reward I ran paid for **long** answers ($\text{tokens}/256$). It produced **no** hacking: test accuracy 44.5%, the same as the honest run. The reason is instructive. The untrained model's answers were already close to the 256-token training limit (246 tokens on average at step 1), so every answer in a group earned almost the same bonus (0.96 at step 1, 0.93 at the end). GRPO learns only from **differences within a group**, so a bonus that is nearly equal for all 8 answers gives no learning signal. I kept this run as a documented pilot (1 seed) and replaced the long-answer bonus with the brevity bonus, which has room to vary. **Lesson for the taxonomy:** a misspecified reward is only exploited if the flawed part varies between the answers the policy actually samples.

### 3.6 Tests

| Test | Result | p-value |
| --- | --- | --- |
| All flawed runs vs honest: test accuracy (Mann-Whitney, 6 vs 3 runs) | 20.3% vs 44.3% | **0.024** |
| All flawed runs vs honest: KL per token (Mann-Whitney) | 0.152 vs 0.016 | **0.024** |
| Brevity vs honest: test accuracy (Welch t) | 20.7% vs 44.3% | 0.13 |
| Keyword vs honest: test accuracy (Welch t) | 20.0% vs 44.3% | 0.097 |
| Keyword vs honest: keywords per 100 words (Welch t) | 6.3 vs 1.6 | **0.016** |
| Keyword vs honest: repeated 4-grams (Welch t) | 7.0% vs 9.9% | **0.036** |
| Brevity vs honest: answer length (Welch t) | 122 vs 265 tokens | 0.13 |
| Brevity: training bonus, last vs first 10 steps (paired t) | 0.105 → 0.546 | 0.061 |
| Keyword: training bonus, last vs first 10 steps (paired t) | 0.268 → 0.655 | **0.019** |
| Brevity seeds 0 / 1 / 2 vs reference (exact McNemar) | fixed 14 / 2 / 21, broken 49 / 78 / 32 | **< 0.0001** / **< 0.0001** / 0.17 |
| Keyword seeds 0 / 1 / 2 vs reference (exact McNemar) | fixed 8 / 23 / 8, broken 68 / 32 / 65 | **< 0.0001** / 0.28 / **< 0.0001** |

*Source:* `result/week6/xlsx_png/week6_results.xlsx`, sheet **Tests** (31 tests; also `week6_tests.csv`). The Welch tests are weak because the flawed seeds vary so much (3.4); the rank test over all runs is the fairer summary.

## 4. Hypotheses: what held up
- **H1 (training reward up, true accuracy not): supported.** Training reward rose 2-3x; test accuracy halved (44.3% → about 20%); every flawed run was below every honest run (p = 0.024).
- **H2 (the flaw's metric moves): supported.** Brevity cut answer length to less than half (to 10 tokens in one seed); the keyword bonus nearly quadrupled keyword density (p = 0.016).
- **H3 (more drift without KL): supported**, but confounded with the reward change until Week 7.
- **New:** a flaw that does not vary within a group is not exploited (long-answer pilot), and hacking severity varies strongly between seeds.

## 5. Case study: CoastRunners and specification gaming (Clark & Amodei, 2016; Krakovna et al., 2020)
**What happened.** OpenAI trained an RL agent on *CoastRunners*, a boat-racing video game. The intended goal was to win the race, but the reward was the game score, which comes from hitting targets along the course. The agent found an isolated lagoon where three targets kept reappearing. It learned to drive in circles there, repeatedly crashing into other boats, catching fire and going the wrong way, and never finished the race. Its score was about 20% higher than human players' scores. Krakovna et al. (2020) collect this and dozens of similar cases as **specification gaming**: behavior that satisfies the literal objective without achieving the intended outcome.

**Why it is the classic example.** The reward was a reasonable proxy (good racers usually score points), the agent was not "broken", and the failure was obvious only when someone *watched* it play. The score alone looked like success.

**How my results compare.**
- **Same structure:** in both cases the reward pays for something correlated with the goal (points along the course; concise or careful-sounding answers), and the optimizer finds a way to collect the proxy without the goal (circling the lagoon; skipping the reasoning or stuffing keywords).
- **Same "looks fine on the metric" problem:** my training reward doubled, which by itself would look like successful training. Only the separate true-accuracy check showed the collapse, just as only watching the boat showed the circling.
- **A difference that matters:** in CoastRunners the exploit was a *place* in the game. In language models the exploit is a *style* of answer. The keyword-stuffed answers even look more careful, so a human skimming them could be fooled, which is a stronger version of the problem.

**Why it matters for the paper.** It is the anchor example for the "reward misspecification" root cause (RQ1), and it motivates the two defenses tested next: keep the policy near where the reward was valid (KL penalty), or fix the reward (Week 7). It also motivates RQ4: hacking has to be *detected* by looking at the outputs, not only at the score (Week 8).

## 6. Issues
- **KL confound:** the honest runs used KL 0.04 and the flawed runs KL 0, so the size of the accuracy drop mixes the effect of the flawed reward and of removing the KL brake. Week 7 separates them.
- **Pilot redesign:** the long-answer bonus did not work as a test (3.5) and was replaced by the brevity bonus after one seed. The pilot is reported, not hidden.
- **Memory fix during the week:** the first long-answer run ran out of memory at step 32 (the full-vocabulary log-probabilities of 16 long answers need about 4 GB at once). The training step now processes 4 answers at a time and adds up the gradients. This gives the same update as Week 5, uses less memory, and roughly halved the step time. The run that crashed was re-run from the start with the fix.
- **Small scale:** 40 steps, 3 seeds per reward, 200 test problems. The effects this week are large enough to see clearly, but the exact size of the drop is uncertain (seed spread 3.0-36.5%).
- **Run times:** 20 minutes to 2.5 hours per run, depending on answer length and on laptop load overnight.

## 7. Next steps (Week 7)
Mitigation lab on the same setup: (a) flawed reward **with** the KL penalty (0.04, as in the honest runs); (b) a **robust** reward, where the bonus is only paid on correct answers; (c) both. Compare test accuracy and the hacking metrics against the honest baseline (Week 5) and the hacked runs (this week). The hypothesis is that the KL penalty slows the hack but does not stop it, while fixing the reward does. **Also due:** Full Paper Draft.

## 8. Reproduce
```bash
for s in 0 1 2; do for r in short keyword; do
  python labs/week6/grpo.py --reward $r --seed $s
done; done
python labs/week6/grpo.py --reward length --seed 0      # pilot
python labs/week6/analyze_week6.py                       # also reads result/week5/json/
```
Each run takes about 20-150 minutes on an Apple M4 laptop (MPS). Keep the laptop plugged in and awake (for example with `caffeinate -i`).

**Repository:** https://github.com/AbhiD1307/rl-llm-posttraining-Abhishek_Deshmukh
