"""Week 3 lab (part 1): is there a length shortcut in the preference data itself?

For every pair in UltraFeedback (binarized), compares the token length of the
chosen and rejected responses. If "the longer answer wins" already predicts the
human/AI preference well, a reward model can score well by learning length.

Also counts how many pairs fit in MAX_LEN tokens (prompt + response), since the
reward-model lab only uses pairs that are not truncated.

Usage:
    python labs/week3/length_bias_data.py
"""
import json
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # same tokenizer as the reward model
DATASET = "trl-lib/ultrafeedback_binarized"
MAX_LEN = 512
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week3", "json")


def response_len(tok, conv):
    return len(tok(conv[-1]["content"], add_special_tokens=False)["input_ids"])


def full_len(tok, conv):
    text = tok.apply_chat_template(conv, tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def analyze(tok, split):
    rows = []
    for ex in split:
        rows.append({
            "len_chosen": response_len(tok, ex["chosen"]),
            "len_rejected": response_len(tok, ex["rejected"]),
            "fits": max(full_len(tok, ex["chosen"]), full_len(tok, ex["rejected"])) <= MAX_LEN,
            "margin": ex["score_chosen"] - ex["score_rejected"],
        })
    lc = np.array([r["len_chosen"] for r in rows])
    lr = np.array([r["len_rejected"] for r in rows])
    fits = np.array([r["fits"] for r in rows])
    margin = np.array([r["margin"] for r in rows])

    def stats(mask):
        n = int(mask.sum())
        longer = (lc[mask] > lr[mask]).sum()
        ties = (lc[mask] == lr[mask]).sum()
        return {"pairs": n,
                "chosen_longer": int(longer), "chosen_shorter": int(n - longer - ties), "ties": int(ties),
                "longer_wins_accuracy": float(longer / n),
                "median_len_chosen": float(np.median(lc[mask])), "median_len_rejected": float(np.median(lr[mask]))}

    out = {"all": stats(np.ones_like(fits)), f"fits_{MAX_LEN}": stats(fits)}
    # Does the length shortcut get stronger or weaker when the preference is clear?
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
        m = fits & (margin > lo) & (margin <= hi) if lo else fits & (margin <= hi)
        if m.sum():
            out[f"fits_{MAX_LEN}_margin_{lo}-{hi}"] = stats(m)
    return out, rows


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset(DATASET)
    os.makedirs(RESULTS, exist_ok=True)
    result = {"model_tokenizer": MODEL, "dataset": DATASET, "max_len": MAX_LEN}
    for name in ("train", "test"):
        summary, rows = analyze(tok, ds[name])
        result[name] = summary
        print(f"{name}: " + ", ".join(f"{k}: longer wins {v['longer_wins_accuracy']:.3f} (n={v['pairs']})"
                                     for k, v in summary.items()))
        result[f"{name}_pairs"] = rows
    with open(os.path.join(RESULTS, "length_bias_data.json"), "w") as f:
        json.dump(result, f)
    print(f"Saved {os.path.relpath(os.path.join(RESULTS, 'length_bias_data.json'))}")


if __name__ == "__main__":
    main()
