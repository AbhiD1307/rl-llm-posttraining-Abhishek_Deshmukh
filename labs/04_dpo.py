"""Week 3 lab: Direct Preference Optimization (DPO) with LoRA.

Learning goals: how DPO removes the separate reward model and RL loop,
the role of beta (strength of the implicit KL constraint), and the
reference model. Run with --beta 0.05, 0.1 and 0.5 and compare
reward margins and sample outputs.

Usage:
    python labs/04_dpo.py --quick
    python labs/04_dpo.py --beta 0.1 --train-size 5000
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--train-size", type=int, default=5000)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.train_size = 200
    out_dir = f"outputs/04_dpo_beta{args.beta}"

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    ds = load_dataset(DATASET)
    train = ds["train"].shuffle(seed=0).select(range(args.train_size))
    test = ds["test"].shuffle(seed=0).select(range(min(200, len(ds["test"]))))

    cfg = DPOConfig(
        output_dir=out_dir, beta=args.beta, num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=5e-6, max_length=512, logging_steps=10,
        eval_strategy="steps", eval_steps=100,
        report_to="none" if args.quick else "wandb",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=test,
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(out_dir)
    print("Check rewards/margins and rewards/accuracies in the logs for your report.")


if __name__ == "__main__":
    main()
