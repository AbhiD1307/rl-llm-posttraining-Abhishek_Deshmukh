# A Taxonomy of Reward Hacking in RL Post-Training of Language Models

Working outline. Milestones: proposal Oct 18 · annotated bibliography Nov 8 ·
full draft Nov 29 · final Dec 11.

1. **Introduction** – why reward design decides the outcome of RL post-training; contributions.
2. **Background** – RLHF with PPO, DPO, GRPO and verifiable rewards; Goodhart's law.
3. **Method** – how cases were collected and coded (behavior type × root cause).
4. **Taxonomy**
   - Root causes: reward misspecification · reward-model error / over-optimization · optimization pressure
   - Behaviors: length exploitation · sycophancy · format gaming · keyword stuffing · evaluator exploitation
5. **Mitigations mapped to causes** – KL penalty, reward ensembles, length/format constraints, process rewards.
6. **Small-scale reproduction** – Weeks 4-6 labs: baseline vs. flawed reward vs. mitigated (accuracy, length, rubric scores).
7. **Discussion and limitations** – small models, one task, rubric reliability.
8. **Conclusion**

## Starting bibliography
- Schulman et al. (2017). Proximal Policy Optimization Algorithms.
- Ouyang et al. (2022). Training language models to follow instructions with human feedback.
- Rafailov et al. (2023). Direct Preference Optimization.
- Shao et al. (2024). DeepSeekMath (introduces GRPO).
- Skalse et al. (2022). Defining and Characterizing Reward Hacking.
- Gao, Schulman, Hilton (2023). Scaling Laws for Reward Model Overoptimization.
- Singhal et al. (2023). A Long Way to Go: Investigating Length Correlations in RLHF.
- Sharma et al. (2023). Towards Understanding Sycophancy in Language Models.
- Lightman et al. (2023). Let's Verify Step by Step.
- Coste et al. (2023). Reward Model Ensembles Help Mitigate Overoptimization.
