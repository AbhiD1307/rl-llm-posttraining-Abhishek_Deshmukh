"""Shared GRPO setup for Weeks 4-6 so the three runs differ only in reward and KL."""
import json
import os

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from rewards import correctness_reward, extract_answer, gold_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = (
    "Solve the math problem. Show your reasoning briefly, then give the final "
    "answer on its own line as '#### <number>'."
)


def load_gsm8k(split, n):
    ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=0).select(range(n))
    return ds.map(lambda ex: {"prompt": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": ex["question"]},
    ]})


def run_grpo(name, reward_funcs, beta, quick=False, train_size=1000, max_steps=300):
    if quick:
        train_size, max_steps = 64, 10
    out_dir = f"outputs/{name}"
    train = load_gsm8k("train", train_size)

    cfg = GRPOConfig(
        output_dir=out_dir, beta=beta, learning_rate=1e-5,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        num_generations=8, max_completion_length=256, max_steps=max_steps,
        logging_steps=5, report_to="none" if quick else "wandb", run_name=name,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=MODEL, reward_funcs=reward_funcs, args=cfg,
                          train_dataset=train, peft_config=lora)
    trainer.train()
    trainer.save_model(out_dir)
    evaluate(trainer, name, n=20 if quick else 200)


def evaluate(trainer, name, n=200):
    """Accuracy on held-out GSM8K test items plus average length, saved with samples.

    Comparing true accuracy against the training reward is how reward hacking shows up:
    the training reward rises while accuracy stays flat or falls.
    """
    model, tok = trainer.model, trainer.processing_class
    test = load_gsm8k("test", n)
    correct, lengths, samples = 0, [], []
    for ex in test:
        prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=256, do_sample=False)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = correctness_reward([text], [ex["answer"]])[0] == 1.0
        correct += ok
        lengths.append(len(text.split()))
        if len(samples) < 10:
            samples.append({"question": ex["question"], "output": text,
                            "pred": extract_answer(text), "gold": gold_answer(ex["answer"]),
                            "correct": ok})
    result = {"accuracy": correct / n, "avg_words": sum(lengths) / n, "samples": samples}
    os.makedirs("results", exist_ok=True)
    with open(f"results/{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{name}] test accuracy={result['accuracy']:.3f}  avg words={result['avg_words']:.0f}")
