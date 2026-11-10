<div class="title"><div class="kicker">Independent Study</div><h1>Annotated Bibliography - Week 5 (Nov 9)</h1></div>

**Student:** Abhishek Deshmukh

**Mentor:** Prof. Dr. Dong Si

**Due:** Mon Nov 9, 2026, 11:59 pm

**Project:** Reinforcement Learning for LLM Post-Training: Reward Design and Reward Hacking

Each entry gives the full reference, a short summary, and how the source is used in the final paper. The tag after each title shows which research question it supports: **RQ1** root causes of reward hacking, **RQ2** where PPO, DPO and GRPO are exposed, **RQ3** mitigations, **RQ4** detection and evaluation. Sources are grouped by topic.

## A. RL foundations

**1. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning, 8*(3-4), 229-256.** *(RQ2)*
Introduces REINFORCE: the gradient of expected return can be estimated by weighting the log-probability gradient of each action by the return that followed. It shows that subtracting a baseline keeps the estimate unbiased and can reduce its variance. *Use:* the starting point of the method comparison. Weeks 1-2 reproduced both the baseline effect (it helped at learning rate 1e-3, p = 0.037) and the instability of plain REINFORCE (4/10 collapsed runs at 1e-2). GRPO's group baseline is a direct descendant of this idea.

**2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.** *(RQ2, RQ3)*
Proposes PPO, which limits each policy update by clipping the probability ratio between the new and old policy, so a batch can be reused for several epochs without the policy moving too far. It is simpler than TRPO and performs as well or better on standard benchmarks. *Use:* PPO is the optimizer in classic RLHF. Week 2 showed that the clip range directly controls the size of each update (about 11x larger KL per update from clip 0.1 to 0.4). This "step size" control is one of the mitigations discussed for RQ3.

## B. Learning from human preferences

**3. Christiano, P. F., Leike, J., Brown, T., Martic, M., Legg, S., & Amodei, D. (2017). Deep reinforcement learning from human preferences. *Advances in Neural Information Processing Systems 30*.** *(RQ1)*
Shows that an agent can learn complex behaviors from a reward model trained on human comparisons of short clips, using feedback on less than 1% of interactions. It also reports cases where the agent exploited the learned reward. *Use:* the origin of the learned-reward approach, and an early documented example of a policy exploiting a reward model, the "reward-model error" root cause in my taxonomy.

**4. Stiennon, N., Ouyang, L., Wu, J., Ziegler, D. M., Lowe, R., Voss, C., Radford, A., Amodei, D., & Christiano, P. (2020). Learning to summarize from human feedback. *Advances in Neural Information Processing Systems 33*.** *(RQ1, RQ3)*
Applies RLHF to summarization: a reward model trained on human comparisons, then PPO with a KL penalty to the supervised model. Optimizing the reward model too hard produced summaries that the reward model rated highly but humans rated worse. *Use:* one of the first clear language-model examples of over-optimization, and the source of the KL penalty as a standard mitigation.

**5. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., et al. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems 35*.** *(RQ2)*
Describes the InstructGPT pipeline: supervised fine-tuning, a reward model trained on human rankings, and PPO with a KL penalty. A 1.3B RLHF model was preferred by labelers over the 175B GPT-3. *Use:* the reference description of the three-step RLHF recipe used in the background section, and the PPO side of the method comparison.

## C. Direct preference optimization

**6. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. *Advances in Neural Information Processing Systems 36*.** *(RQ2)*
Derives a loss that trains the policy directly on preference pairs by using the closed-form solution of the KL-regularized RLHF objective. There is no separate reward model and no RL sampling loop, and results match or beat PPO-based RLHF on their tasks. *Use:* the DPO side of RQ2. Week 4 implemented the loss and showed that beta controls drift from the reference (KL about 10x higher at beta 0.05 than at 0.5).

**7. Park, R., Rafailov, R., Ermon, S., & Finn, C. (2024). Disentangling length from quality in direct preference optimization. *Findings of the Association for Computational Linguistics: ACL 2024*.** *(RQ1, RQ3)*
Shows that DPO exploits the length bias in preference data, producing much more verbose outputs, and proposes a length-regularized DPO objective that keeps most of the quality gain with far less length increase. *Use:* the Week 4 case study, matching my finding that low-beta DPO wrote longer answers. Also an example of a mitigation that targets the root cause.

**8. Rafailov, R., Chittepu, Y., Park, R., Sikchi, H., Hejna, J., Knox, W. B., Finn, C., & Niekum, S. (2024). Scaling laws for reward model overoptimization in direct alignment algorithms. *arXiv:2406.02900*.** *(RQ1, RQ2)*
Shows that direct alignment methods such as DPO over-optimize in the same way as RLHF: quality first rises and then falls as the policy moves further from the reference, especially at small beta, often together with longer outputs. *Use:* supports the claim in RQ2 that removing the explicit reward model does not remove over-optimization; it moves the problem into beta.

## D. GRPO and verifiable rewards

**9. Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., et al. (2021). Training verifiers to solve math word problems. *arXiv:2110.14168*.** *(RQ3)*
Introduces GSM8K, 8.5K grade-school math word problems with numeric answers, and shows that training a verifier to rank sampled solutions improves accuracy. *Use:* GSM8K is the task for the Weeks 5-7 reproduction, because its answers can be checked exactly by a rule, which makes "true" accuracy measurable even when the training reward is flawed.

**10. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv:2402.03300*.** *(RQ2)*
Introduces GRPO: for each question, sample a group of answers and use each answer's reward relative to the group mean as its advantage, removing PPO's value network and saving memory. A KL penalty to the reference model is added directly to the loss. *Use:* the algorithm implemented in Week 5, and the GRPO side of the method comparison.

**11. DeepSeek-AI (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948*.** *(RQ1, RQ3)*
Trains reasoning models with GRPO and simple rule-based rewards (answer correctness and output format) instead of a neural reward model, and reports that the authors avoided neural reward models partly because of reward hacking at scale. *Use:* the main motivation for verifiable rewards as a mitigation, and the template for the Week 5 reward (correct answer plus a format bonus).

**12. Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., et al. (2023). Let's verify step by step. *arXiv:2305.20050*.** *(RQ3)*
Compares outcome supervision (reward only for the final answer) with process supervision (reward for each reasoning step) on the MATH dataset. A process reward model selected correct solutions far more reliably. *Use:* discussed as a mitigation in Week 7: rewarding only the final answer cannot tell good reasoning from lucky or hacked reasoning.

## E. Reward hacking and over-optimization

**13. Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., & Mané, D. (2016). Concrete problems in AI safety. *arXiv:1606.06565*.** *(RQ1)*
Lists five practical safety problems, including "avoiding reward hacking", where an agent finds an unintended way to score highly, and gives possible remedies. *Use:* the standard starting definition of reward hacking in the introduction.

**14. Krakovna, V., Uesato, J., Mikulik, V., Rahtz, M., Everitt, T., Kumar, R., Kenton, Z., Leike, J., & Legg, S. (2020). Specification gaming: The flip side of AI ingenuity. *DeepMind Blog*, April 21, 2020.** *(RQ1)*
Collects dozens of documented examples where agents satisfied the literal objective but not the intended one, such as the CoastRunners boat that circles to collect points instead of finishing the race. *Use:* the source of examples for the taxonomy, and the Week 6 case study.

**15. Skalse, J., Howe, N. H. R., Krasheninnikov, D., & Krueger, D. (2022). Defining and characterizing reward hacking. *Advances in Neural Information Processing Systems 35*.** *(RQ1)*
Gives a formal definition: a proxy reward is "unhackable" if increasing it can never decrease the true reward. It shows that this condition is very restrictive, so almost any simplified proxy can in principle be hacked. *Use:* the formal backing for the taxonomy, explaining why hacking is expected rather than rare.

**16. Pan, A., Bhatia, K., & Steinhardt, J. (2022). The effects of reward misspecification: Mapping and mitigating misaligned models. *International Conference on Learning Representations*.** *(RQ1, RQ4)*
Builds environments with deliberately misspecified rewards and finds that more capable agents exploit them more, sometimes with sudden "phase transitions" in behavior. It proposes anomaly detection to catch them. *Use:* supports the "reward misspecification" root cause, and motivates checking hacking metrics during training (RQ4).

**17. Gao, L., Schulman, J., & Hilton, J. (2023). Scaling laws for reward model overoptimization. *Proceedings of the 40th International Conference on Machine Learning*.** *(RQ1, RQ3)*
Uses a large "gold" reward model to measure how true quality changes as a policy is optimized against a smaller proxy reward model. Gold reward first rises and then falls in a predictable way as the KL distance grows, and larger reward models over-optimize more slowly. *Use:* the main quantitative description of over-optimization, the "optimization pressure" root cause, and the model for the planned Week 6 proxy-vs-true curve.

**18. Singhal, P., Goyal, T., Xu, J., & Durrett, G. (2023). A long way to go: Investigating length correlations in RLHF. *arXiv:2310.03716*.** *(RQ1)*
Finds that RLHF makes outputs longer and that a large part of the reward improvement can be explained by length alone; reward models learn length from the preference data. *Use:* the Week 3 case study, matching my finding that a reward model trained on UltraFeedback relied on length (0.70 vs 0.49 accuracy for longer vs shorter preferred answers).

**19. Coste, T., Anwar, U., Kirk, R., & Krueger, D. (2024). Reward model ensembles help mitigate overoptimization. *International Conference on Learning Representations*.** *(RQ3)*
Shows that combining several reward models conservatively (for example, taking the worst-case score) reduces over-optimization in both best-of-n sampling and PPO. *Use:* a mitigation compared in Week 7; it targets the reward-model-error root cause without changing the optimizer.

## F. Evaluation and sycophancy

**20. Sharma, M., Tong, M., Korbak, T., Duvenaud, D., Bowman, S. R., Durmus, E., et al. (2023). Towards understanding sycophancy in language models. *arXiv:2310.13548*.** *(RQ1, RQ4)*
Shows that several RLHF-trained assistants tell users what they want to hear, and that human preference data and preference models sometimes favor convincing sycophantic answers over correct ones. *Use:* a real-world case of reward-model error for the taxonomy, and part of the Week 8 discussion of evaluation and emerging trends.

---
**Note on scope:** all experiments in this study use public datasets (UltraFeedback, GSM8K) and small open models (SmolLM2-135M, Qwen2.5-0.5B). No iCare data, no mental-health tasks and no DAIS GPUs are used.
