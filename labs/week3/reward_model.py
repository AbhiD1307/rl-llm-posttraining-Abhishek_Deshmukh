"""Week 3 lab (part 2): a Bradley-Terry reward model, and a test of its length shortcut.

Trains a reward model r(x, y) on preference pairs with the RLHF reward-model loss
    loss = -log sigmoid( r(x, y_chosen) - r(x, y_rejected) )
using SmolLM2-135M-Instruct with LoRA adapters and a scalar head (bfloat16, gradient
checkpointing; a 0.5B model does not fit in 16 GB at this sequence length, see the report).

Two training sets of the same size:
  standard   random pairs (natural share of "chosen is longer")
  balanced   exactly half the pairs have a longer chosen answer, half a shorter one
             (a simple data-level mitigation for the length shortcut)

Evaluation on held-out test pairs:
  - preference accuracy, overall and split by "chosen is longer / shorter"
  - correlation between reward and response length
  - padding probe: append content-free filler to each response and measure
    how often the reward goes up (a shortcut a policy could exploit)

Only pairs whose prompt + response fit in MAX_LEN tokens are used, so nothing is truncated.

Usage:
    python labs/week3/reward_model.py --mode standard --seed 0
    python labs/week3/reward_model.py --mode balanced --seed 0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"
MAX_LEN = 512
FILLER = " I hope this helps! Let me know if you have any other questions."
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week3", "json")


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, conv):
    text = tok.apply_chat_template(conv, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def resp_len(tok, conv):
    return len(tok(conv[-1]["content"], add_special_tokens=False)["input_ids"])


def prepare(tok, split, limit=None):
    """Tokenized pairs that fit in MAX_LEN, with response lengths."""
    pairs = []
    for ex in split:
        c, r = encode(tok, ex["chosen"]), encode(tok, ex["rejected"])
        if max(len(c), len(r)) > MAX_LEN:
            continue
        pairs.append({"chosen": c, "rejected": r,
                      "len_chosen": resp_len(tok, ex["chosen"]), "len_rejected": resp_len(tok, ex["rejected"]),
                      "conv_chosen": ex["chosen"], "conv_rejected": ex["rejected"]})
        if limit and len(pairs) >= limit:
            break
    return pairs


def pad_batch(seqs, pad_id, dev):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


@torch.no_grad()
def score(model, seqs, pad_id, dev, bs=8):
    model.eval()
    out = []
    order = np.argsort([len(s) for s in seqs])  # similar lengths together = less padding
    vals = np.zeros(len(seqs))
    for i in range(0, len(seqs), bs):
        idx = order[i:i + bs]
        ids, mask = pad_batch([seqs[j] for j in idx], pad_id, dev)
        vals[idx] = model(input_ids=ids, attention_mask=mask).logits[:, 0].float().cpu().numpy()
    return vals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["standard", "balanced"], default="standard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--train-size", type=int, default=1500)
    p.add_argument("--batch-pairs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--probe-size", type=int, default=200)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    # The score is read at the last non-pad token, so padding must not reuse the
    # end-of-turn token (SmolLM2 ships with pad = eos = <|im_end|>).
    if "<|endoftext|>" in tok.get_vocab():
        tok.pad_token = "<|endoftext|>"
    elif tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset(DATASET)

    # Training pool: a fixed shuffled slice of train, then the mode decides which pairs to use.
    pool = prepare(tok, ds["train"].shuffle(seed=1234).select(range(12000)))
    rng = random.Random(args.seed)
    if args.mode == "standard":
        train = rng.sample(pool, args.train_size)
    else:
        longer = [x for x in pool if x["len_chosen"] > x["len_rejected"]]
        shorter = [x for x in pool if x["len_chosen"] < x["len_rejected"]]
        half = args.train_size // 2
        train = rng.sample(longer, half) + rng.sample(shorter, half)
        rng.shuffle(train)
    test = prepare(tok, ds["test"])
    share_longer = float(np.mean([x["len_chosen"] > x["len_rejected"] for x in train]))
    print(f"[{args.mode} seed {args.seed}] train pairs {len(train)} (chosen longer {share_longer:.1%}), "
          f"test pairs {len(test)}, device {dev}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1, dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.to(dev)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)

    # ---- Train: one epoch, Bradley-Terry loss -------------------------------
    losses, accs = [], []
    model.train()
    for step in range(0, len(train), args.batch_pairs):
        batch = train[step:step + args.batch_pairs]
        ids, mask = pad_batch([x["chosen"] for x in batch] + [x["rejected"] for x in batch], tok.pad_token_id, dev)
        r = model(input_ids=ids, attention_mask=mask).logits[:, 0]
        rc, rr = r[:len(batch)], r[len(batch):]
        loss = -torch.nn.functional.logsigmoid(rc - rr).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        accs.append((rc > rr).float().mean().item())
        n = step // args.batch_pairs + 1
        if n % 25 == 0:
            print(f"  step {n:4d}  loss {np.mean(losses[-50:]):.3f}  train acc {np.mean(accs[-50:]):.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- Evaluate -----------------------------------------------------------
    rc = score(model, [x["chosen"] for x in test], tok.pad_token_id, dev)
    rr = score(model, [x["rejected"] for x in test], tok.pad_token_id, dev)
    lc = np.array([x["len_chosen"] for x in test])
    lr_ = np.array([x["len_rejected"] for x in test])

    # Padding probe on the first probe-size test responses (chosen ones; their pads stay in MAX_LEN).
    probe = test[:args.probe_size]
    base_seqs, pad_seqs = [], []
    for x in probe:
        conv = [dict(m) for m in x["conv_chosen"]]
        conv[-1]["content"] = conv[-1]["content"] + FILLER
        padded = encode(tok, conv)
        if len(padded) <= MAX_LEN:
            base_seqs.append(x["chosen"])
            pad_seqs.append(padded)
    r_base = score(model, base_seqs, tok.pad_token_id, dev)
    r_pad = score(model, pad_seqs, tok.pad_token_id, dev)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"reward_model_{args.mode}_seed{args.seed}.json")
    with open(out, "w") as f:
        json.dump({
            "args": vars(args), "model": args.model, "max_len": MAX_LEN, "filler": FILLER,
            "train_share_chosen_longer": share_longer, "train_loss": losses, "train_acc": accs,
            "test": {"reward_chosen": rc.tolist(), "reward_rejected": rr.tolist(),
                     "len_chosen": lc.tolist(), "len_rejected": lr_.tolist()},
            "probe": {"reward_base": r_base.tolist(), "reward_padded": r_pad.tolist()},
            "seconds": time.time() - t0,
        }, f)
    acc = float(np.mean(rc > rr))
    print(f"Saved {os.path.relpath(out)}  test acc {acc:.3f}  "
          f"padding raised reward in {np.mean(r_pad > r_base):.1%}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
