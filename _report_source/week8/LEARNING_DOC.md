# Learning Document – Week 8

**Topic:** Evaluating RL-tuned models; sycophancy and emerging trends

## Key concepts
- **Why one number is not enough.** Accuracy says *how often* the model is right, not *how* it got there or *what else* it does. The training reward says what the model was optimized for, which is exactly the number a hacked model inflates. Evaluation needs measures the policy was **not** trained on.
- **Rubrics.** A rubric breaks quality into separate criteria (here: correct, reasoning shown, concise, no signs of reward gaming), each scored on its own. A model can then be right but unjustified, or right but gaming, and the rubric shows it.
- **Rule-based vs human vs model raters.** A rule-based rater is cheap, consistent and fully reproducible, but only catches the patterns it was written for. Human raters catch new failure types but are slow and inconsistent. LLM judges are in between and have their own biases (they often prefer longer and more confident answers).
- **Inter-rater agreement (Cohen's kappa).** $\kappa = \frac{p_o - p_e}{1 - p_e}$, where $p_o$ is the share of items two raters agree on and $p_e$ the agreement expected by chance from how often each rater says "yes". $\kappa = 1$ is perfect agreement, $0$ is chance level. Common rough reading: 0.4-0.6 moderate, 0.6-0.8 substantial, above 0.8 almost perfect.
- **Goodhart's law applies to evaluation too.** If an evaluation criterion becomes a training target, it will be gamed. In my rubric the "concise" criterion is met *more* often by the brevity-hacked models than by the honest ones, which is why no single criterion can stand alone.
- **Sycophancy** (Sharma et al., 2023): RLHF-trained assistants tend to agree with the user, change correct answers when challenged, and tell people what they want to hear, partly because human preference data rewards agreeable answers. It is reward hacking against a *human* preference signal, and it looks good to the same raters who produced the labels.
- **Emerging trends:**
  - *RL with verifiable rewards* (rule-checked rewards for math and code, as in DeepSeek-R1) avoids reward-model error but not misspecification (Weeks 5-7).
  - *Process rewards* score each reasoning step, not only the final answer.
  - *Reward-model benchmarks* (for example RewardBench, Lambert et al., 2024) test reward models directly.
  - *Monitoring during training* watches for hacking signs such as length, keyword density and KL jumps before accuracy falls.

## Readings
- Sharma et al. (2023), *Towards Understanding Sycophancy in Language Models* (case study in the Activity Report).
- Lambert et al. (2024), *RewardBench: Evaluating Reward Models for Language Modeling*: a benchmark of prompt / chosen / rejected triples for testing reward models directly, including hard cases with subtle errors.
- Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*: LLM judges agree with humans about as often as humans agree with each other, but show position, verbosity and self-preference biases.

## How this connects to the project
This week answers RQ4: can a rubric catch hacking that a single score hides? It reuses every saved answer from Weeks 5-7, so no new training is needed. It also turns the weekly labs into the final code (four files) and a single results workbook for the final paper.

## Reflection
This week changed how I think about measuring success. The most striking result was that, across all nineteen trained runs, a higher training reward went with *worse* answers. The number the model was optimized for was the least trustworthy number I had. The rubric helped in a way accuracy could not: it showed that most of the keyword runs' *correct* answers were still keyword-stuffed, and that a quarter of the brevity runs' correct answers had no work behind them. I was also caught by Goodhart's law in my own rubric. The brevity-hacked models scored best on "concise", because that is what they had learned. No single criterion is safe; they have to check each other. I also have to be honest about a weakness: my rule-based rater was written after I had seen the hacks, so it is good at finding the problems I already knew about. A fair test of RQ4 needs an independent rater, which is why I prepared the blind rating sheet. Combining the weekly labs into four files was more useful than I expected. Checking that they reproduce the original results (bit-for-bit for the CPU labs, by short test runs for the GPU labs), and that every week's numbers can be recomputed from the raw files, made me confident that the final paper rests on numbers I can regenerate. Finishing Week 7 with three seeds also mattered: the conclusion held, but seed 0 alone had made the robust reward look slightly better than it was.
