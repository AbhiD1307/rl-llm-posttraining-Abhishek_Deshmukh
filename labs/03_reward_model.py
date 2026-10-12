"""Week 2 lab: train a reward model on public preference pairs (RLHF step 2).

Learning goals: the Bradley-Terry loss  -log sigmoid(r(chosen) - r(rejected)),
preference accuracy, and how a reward model can pick up shortcuts such as
"longer answer = better". The script reports the correlation between reward
and response length so you can check for that shortcut.

Usage:
    python labs/03_reward_model.py --quick
    python labs/03_reward_model.py --train-size 5000
"""
import argparse

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--train-size", type=int, default=5000)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--output-dir", default="outputs/03_reward_model")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.train_size, args.eval_size = 200, 50

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id

    ds = load_dataset(DATASET)
    train = ds["train"].shuffle(seed=0).select(range(args.train_size))
    test = ds["test"].shuffle(seed=0).select(range(args.eval_size))

    cfg = RewardConfig(
        output_dir=args.output_dir, num_train_epochs=1,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        learning_rate=1e-5, max_length=512, logging_steps=10,
        eval_strategy="steps", eval_steps=100, report_to="wandb" if not args.quick else "none",
    )
    trainer = RewardTrainer(model=model, args=cfg, train_dataset=train,
                            eval_dataset=test, processing_class=tok)
    trainer.train()
    trainer.save_model(args.output_dir)

    # Shortcut check: does the reward simply track length?
    model.eval()
    rewards, lengths = [], []
    for ex in test:
        for key in ("chosen", "rejected"):
            text = tok.apply_chat_template(ex[key], tokenize=False)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
            with torch.no_grad():
                rewards.append(model(**enc).logits[0, 0].item())
            lengths.append(enc["input_ids"].shape[1])
    corr = np.corrcoef(rewards, lengths)[0, 1]
    print(f"Correlation(reward, length) on eval set: {corr:.3f}")
    print("A high positive value suggests a length shortcut; discuss it in your report.")


if __name__ == "__main__":
    main()
