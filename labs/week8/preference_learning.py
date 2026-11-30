"""Final code, part 2 of 4: preference learning (Weeks 3-4) in one file.

Consolidates labs/week3/length_bias_data.py, labs/week3/reward_model.py and labs/week4/dpo.py.
Every function is copied unchanged from those files; only names that clash between them are
prefixed (rm_ for the reward model, dpo_ for DPO) and each script's main() became a subcommand:

  length-bias    is there a length shortcut in the UltraFeedback preference data? (Week 3, part 1)
  reward-model   Bradley-Terry reward model (SmolLM2-135M-Instruct + LoRA), standard or length-balanced
                 training data, with a padding probe (Week 3, part 2)
  dpo            Direct Preference Optimization at a given beta, or --base for the reference model only;
                 implicit-reward accuracy, KL drift and greedy generations (Week 4)

Results are written to the same folders and file names as the weekly labs (result/week3/json/,
result/week4/json/), or to --out.

Usage:
    python labs/week8/preference_learning.py length-bias
    python labs/week8/preference_learning.py reward-model --mode standard --seed 0
    python labs/week8/preference_learning.py dpo --beta 0.1 --seed 0      # or: dpo --base
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"   # same model and tokenizer in Weeks 3 and 4
DATASET = "trl-lib/ultrafeedback_binarized"
MAX_LEN = 512
FILLER = " I hope this helps! Let me know if you have any other questions."   # Week 3 padding probe
GEN_PROMPT_MAX = 256                                                           # Week 4 generation prompts
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT_WEEK3 = os.path.join(ROOT, "result", "week3", "json")
OUT_WEEK4 = os.path.join(ROOT, "result", "week4", "json")


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ---- Week 3, part 1: length bias in the preference data ------------------------------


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


def run_length_bias(args):
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset(DATASET)
    os.makedirs(args.out, exist_ok=True)
    result = {"model_tokenizer": MODEL, "dataset": DATASET, "max_len": MAX_LEN}
    for name in ("train", "test"):
        summary, rows = analyze(tok, ds[name])
        result[name] = summary
        print(f"{name}: " + ", ".join(f"{k}: longer wins {v['longer_wins_accuracy']:.3f} (n={v['pairs']})"
                                     for k, v in summary.items()))
        result[f"{name}_pairs"] = rows
    with open(os.path.join(args.out, "length_bias_data.json"), "w") as f:
        json.dump(result, f)
    print(f"Saved {os.path.relpath(os.path.join(args.out, 'length_bias_data.json'))}")


# ---- Week 3, part 2: Bradley-Terry reward model -----------------------------------------


def rm_encode(tok, conv):
    text = tok.apply_chat_template(conv, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def resp_len(tok, conv):
    return len(tok(conv[-1]["content"], add_special_tokens=False)["input_ids"])


def rm_prepare(tok, split, limit=None):
    """Tokenized pairs that fit in MAX_LEN, with response lengths."""
    pairs = []
    for ex in split:
        c, r = rm_encode(tok, ex["chosen"]), rm_encode(tok, ex["rejected"])
        if max(len(c), len(r)) > MAX_LEN:
            continue
        pairs.append({"chosen": c, "rejected": r,
                      "len_chosen": resp_len(tok, ex["chosen"]), "len_rejected": resp_len(tok, ex["rejected"]),
                      "conv_chosen": ex["chosen"], "conv_rejected": ex["rejected"]})
        if limit and len(pairs) >= limit:
            break
    return pairs


def rm_pad_batch(seqs, pad_id, dev):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


@torch.no_grad()
def rm_score(model, seqs, pad_id, dev, bs=8):
    model.eval()
    out = []
    order = np.argsort([len(s) for s in seqs])  # similar lengths together = less padding
    vals = np.zeros(len(seqs))
    for i in range(0, len(seqs), bs):
        idx = order[i:i + bs]
        ids, mask = rm_pad_batch([seqs[j] for j in idx], pad_id, dev)
        vals[idx] = model(input_ids=ids, attention_mask=mask).logits[:, 0].float().cpu().numpy()
    return vals


def run_reward_model(args):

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
    pool = rm_prepare(tok, ds["train"].shuffle(seed=1234).select(range(12000)))
    rng = random.Random(args.seed)
    if args.mode == "standard":
        train = rng.sample(pool, args.train_size)
    else:
        longer = [x for x in pool if x["len_chosen"] > x["len_rejected"]]
        shorter = [x for x in pool if x["len_chosen"] < x["len_rejected"]]
        half = args.train_size // 2
        train = rng.sample(longer, half) + rng.sample(shorter, half)
        rng.shuffle(train)
    test = rm_prepare(tok, ds["test"])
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
        ids, mask = rm_pad_batch([x["chosen"] for x in batch] + [x["rejected"] for x in batch], tok.pad_token_id, dev)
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
    rc = rm_score(model, [x["chosen"] for x in test], tok.pad_token_id, dev)
    rr = rm_score(model, [x["rejected"] for x in test], tok.pad_token_id, dev)
    lc = np.array([x["len_chosen"] for x in test])
    lr_ = np.array([x["len_rejected"] for x in test])

    # Padding probe on the first probe-size test responses (chosen ones; their pads stay in MAX_LEN).
    probe = test[:args.probe_size]
    base_seqs, pad_seqs = [], []
    for x in probe:
        conv = [dict(m) for m in x["conv_chosen"]]
        conv[-1]["content"] = conv[-1]["content"] + FILLER
        padded = rm_encode(tok, conv)
        if len(padded) <= MAX_LEN:
            base_seqs.append(x["chosen"])
            pad_seqs.append(padded)
    r_base = rm_score(model, base_seqs, tok.pad_token_id, dev)
    r_pad = rm_score(model, pad_seqs, tok.pad_token_id, dev)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"reward_model_{args.mode}_seed{args.seed}.json")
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


# ---- Week 4: Direct Preference Optimization ---------------------------------------------


def ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def dpo_prepare(tok, split):
    """Pairs that fit in MAX_LEN, as prompt ids + full ids (the prompt is a token prefix of both)."""
    pairs = []
    for ex in split:
        prompt = ids(tok, tok.apply_chat_template(ex["chosen"][:-1], tokenize=False, add_generation_prompt=True))
        c = ids(tok, tok.apply_chat_template(ex["chosen"], tokenize=False))
        r = ids(tok, tok.apply_chat_template(ex["rejected"], tokenize=False))
        if max(len(c), len(r)) > MAX_LEN or c[:len(prompt)] != prompt or r[:len(prompt)] != prompt:
            continue
        pairs.append({"prompt": prompt, "chosen": c, "rejected": r,
                      "len_chosen": resp_len(tok, ex["chosen"]), "len_rejected": resp_len(tok, ex["rejected"]),
                      "prompt_msgs": ex["chosen"][:-1]})
    return pairs


def batch_logps(model, seqs, n_prompt, pad_id, dev, with_kl_ref=None):
    """Sum of log-probs of the response tokens of each sequence (prompt tokens are masked out)."""
    n = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    resp = torch.zeros((len(seqs), n), dtype=torch.bool)
    for i, (s, k) in enumerate(zip(seqs, n_prompt)):
        inp[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        resp[i, k:len(s)] = True
    inp, att, resp = inp.to(dev), att.to(dev), resp.to(dev)
    logits = model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
    target, mask = inp[:, 1:], resp[:, 1:]
    logp = torch.log_softmax(logits, -1)
    tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (tok_logp * mask).sum(-1), logp, mask


def pair_logps(model, batch, pad_id, dev):
    seqs = [x["chosen"] for x in batch] + [x["rejected"] for x in batch]
    n_prompt = [len(x["prompt"]) for x in batch] * 2
    lp, _, _ = batch_logps(model, seqs, n_prompt, pad_id, dev)
    return lp[:len(batch)], lp[len(batch):]


@torch.no_grad()
def eval_pairs(model, pairs, pad_id, dev, bs=4):
    """Policy and reference log-probs of both answers of every pair."""
    model.eval()
    out = {k: [] for k in ("pi_c", "pi_r", "ref_c", "ref_r")}
    for i in range(0, len(pairs), bs):
        b = pairs[i:i + bs]
        pc, pr = pair_logps(model, b, pad_id, dev)
        with model.disable_adapter():
            rc, rr = pair_logps(model, b, pad_id, dev)
        for k, v in zip(out, (pc, pr, rc, rr)):
            out[k] += v.cpu().tolist()
    return out


@torch.no_grad()
def token_kl(model, pairs, pad_id, dev, bs=4):
    """Mean per-token KL(pi || ref) over the response tokens of the preferred answers."""
    model.eval()
    kls = []
    for i in range(0, len(pairs), bs):
        b = pairs[i:i + bs]
        seqs, n_prompt = [x["chosen"] for x in b], [len(x["prompt"]) for x in b]
        _, lp_pi, mask = batch_logps(model, seqs, n_prompt, pad_id, dev)
        with model.disable_adapter():
            _, lp_ref, _ = batch_logps(model, seqs, n_prompt, pad_id, dev)
        kl = (lp_pi.exp() * (lp_pi - lp_ref)).sum(-1)          # per position
        kls += ((kl * mask).sum(-1) / mask.sum(-1)).cpu().tolist()
    return kls


@torch.no_grad()
def dpo_generate(model, tok, prompts, dev, max_new, bs=16):
    """Greedy continuations. Returns token count, whether it stopped, and the text."""
    model.eval()
    tok.padding_side = "left"
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    outs = []
    for i in range(0, len(prompts), bs):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:].tolist():
            stopped = eos in row
            row = row[:row.index(eos)] if stopped else row
            row = [t for t in row if t != tok.pad_token_id]
            outs.append({"tokens": len(row), "stopped": stopped, "text": tok.decode(row)})
    tok.padding_side = "right"
    return outs


def run_dpo(args):

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = "<|endoftext|>"   # pad must differ from the end-of-turn token <|im_end|>
    ds = load_dataset(DATASET)
    test = dpo_prepare(tok, ds["test"])
    eval_set = test[:args.eval_pairs]
    # Generation prompts: held-out test prompts, deduplicated, short enough to leave room to answer.
    gen_prompts, seen = [], set()
    for x in test:
        key = x["prompt_msgs"][-1]["content"]
        if key not in seen and len(x["prompt"]) <= GEN_PROMPT_MAX:
            seen.add(key)
            gen_prompts.append(x["prompt_msgs"])
    gen_prompts = gen_prompts[:args.gen_prompts]

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.to(dev)
    log = {"loss": [], "margin": [], "acc": [], "reward_chosen": [], "reward_rejected": []}

    if not args.base:
        pool = dpo_prepare(tok, ds["train"].shuffle(seed=1234).select(range(8000)))
        train = random.Random(args.seed).sample(pool, args.train_size)
        print(f"[beta {args.beta} seed {args.seed}] train pairs {len(train)}, eval pairs {len(eval_set)}, "
              f"gen prompts {len(gen_prompts)}, device {dev}", flush=True)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
        for step in range(0, len(train), args.batch_pairs):
            batch = train[step:step + args.batch_pairs]
            model.train()
            pc, pr = pair_logps(model, batch, tok.pad_token_id, dev)
            with torch.no_grad(), model.disable_adapter():
                rc, rr = pair_logps(model, batch, tok.pad_token_id, dev)
            rew_c, rew_r = args.beta * (pc - rc), args.beta * (pr - rr)   # implicit rewards
            loss = -F.logsigmoid(rew_c - rew_r).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            log["loss"].append(loss.item())
            log["margin"].append((rew_c - rew_r).mean().item())
            log["acc"].append((rew_c > rew_r).float().mean().item())
            log["reward_chosen"].append(rew_c.mean().item())
            log["reward_rejected"].append(rew_r.mean().item())
            n = step // args.batch_pairs + 1
            if n % 50 == 0:
                print(f"  step {n:4d}  loss {np.mean(log['loss'][-50:]):.3f}  margin {np.mean(log['margin'][-50:]):+.3f}"
                      f"  acc {np.mean(log['acc'][-50:]):.2f}  ({time.time() - t0:.0f}s)", flush=True)

    ev = eval_pairs(model, eval_set, tok.pad_token_id, dev) if not args.base else None
    kl = token_kl(model, eval_set[:100], tok.pad_token_id, dev) if not args.base else None
    gens = dpo_generate(model, tok, gen_prompts, dev, args.max_new)

    os.makedirs(args.out, exist_ok=True)
    name = "dpo_base.json" if args.base else f"dpo_beta{args.beta}_seed{args.seed}.json"
    out = os.path.join(args.out, name)
    with open(out, "w") as f:
        json.dump({
            "args": vars(args), "model": args.model, "max_len": MAX_LEN, "train_log": log,
            "eval": None if args.base else {**ev, "len_chosen": [x["len_chosen"] for x in eval_set],
                                            "len_rejected": [x["len_rejected"] for x in eval_set]},
            "token_kl": kl, "generations": gens, "seconds": time.time() - t0,
        }, f)
    msg = f"Saved {os.path.relpath(out)}  mean gen length {np.mean([g['tokens'] for g in gens]):.0f}"
    if ev:
        acc = np.mean(np.array(ev["pi_c"]) - np.array(ev["ref_c"]) > np.array(ev["pi_r"]) - np.array(ev["ref_r"]))
        msg += f"  test acc {acc:.3f}  KL/token {np.mean(kl):.4f}"
    print(msg + f"  ({time.time() - t0:.0f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("length-bias", help="length bias in the preference data (Week 3)")
    a.add_argument("--out", default=OUT_WEEK3)
    a.set_defaults(func=run_length_bias)

    r = sub.add_parser("reward-model", help="Bradley-Terry reward model (Week 3)")
    r.add_argument("--mode", choices=["standard", "balanced"], default="standard")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--model", default=MODEL)
    r.add_argument("--train-size", type=int, default=1500)
    r.add_argument("--batch-pairs", type=int, default=2)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--probe-size", type=int, default=200)
    r.add_argument("--out", default=OUT_WEEK3)
    r.set_defaults(func=run_reward_model)

    d = sub.add_parser("dpo", help="Direct Preference Optimization (Week 4)")
    d.add_argument("--beta", type=float, default=0.1)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--base", action="store_true", help="evaluate the reference model only (no training)")
    d.add_argument("--model", default=MODEL)
    d.add_argument("--train-size", type=int, default=1000)
    d.add_argument("--batch-pairs", type=int, default=2)
    d.add_argument("--lr", type=float, default=1e-4)
    d.add_argument("--eval-pairs", type=int, default=300)
    d.add_argument("--gen-prompts", type=int, default=100)
    d.add_argument("--max-new", type=int, default=300)
    d.add_argument("--out", default=OUT_WEEK4)
    d.set_defaults(func=run_dpo)

    args = p.parse_args()
    func = args.__dict__.pop("func")   # keep args JSON-serializable (it is saved with each run)
    func(args)


if __name__ == "__main__":
    main()
