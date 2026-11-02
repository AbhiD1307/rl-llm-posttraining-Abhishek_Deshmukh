"""Week 4 lab: Direct Preference Optimization (DPO), and what beta does.

DPO trains the policy directly on preference pairs, with no separate reward model:
    loss = -log sigmoid( beta * [ (log pi(y_c|x) - log ref(y_c|x)) - (log pi(y_r|x) - log ref(y_r|x)) ] )
The policy's *implicit reward* is r(x, y) = beta * (log pi(y|x) - log ref(y|x)). beta sets how
strongly the policy is tied to the reference model (it plays the role of the KL coefficient in RLHF).

Same model and data as Week 3 (SmolLM2-135M-Instruct + LoRA, trl-lib/ultrafeedback_binarized,
pairs that fit in 512 tokens), so the results can be compared with the Week 3 reward models.
The reference model is the same network with the LoRA adapters switched off.

Evaluation:
  - implicit-reward preference accuracy on the held-out test pairs, split by whether the
    preferred answer is longer or shorter (the Week 3 length-shortcut test, applied to DPO)
  - drift from the reference: mean per-token KL(pi || ref) on held-out preferred answers
  - generations for held-out prompts (greedy): length, share that never stop, repetition

Usage:
    python labs/week4/dpo.py --base             # reference model only: generations, no training
    python labs/week4/dpo.py --beta 0.1 --seed 0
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
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"
MAX_LEN = 512
GEN_PROMPT_MAX = 256   # generation prompts must be at most this many tokens
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week4", "json")


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def resp_len(tok, conv):
    return len(ids(tok, conv[-1]["content"]))


def prepare(tok, split):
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
def generate(model, tok, prompts, dev, max_new, bs=16):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base", action="store_true", help="evaluate the reference model only (no training)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--train-size", type=int, default=1000)
    p.add_argument("--batch-pairs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-pairs", type=int, default=300)
    p.add_argument("--gen-prompts", type=int, default=100)
    p.add_argument("--max-new", type=int, default=300)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = "<|endoftext|>"   # pad must differ from the end-of-turn token <|im_end|>
    ds = load_dataset(DATASET)
    test = prepare(tok, ds["test"])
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
        pool = prepare(tok, ds["train"].shuffle(seed=1234).select(range(8000)))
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
    gens = generate(model, tok, gen_prompts, dev, args.max_new)

    os.makedirs(RESULTS, exist_ok=True)
    name = "dpo_base.json" if args.base else f"dpo_beta{args.beta}_seed{args.seed}.json"
    out = os.path.join(RESULTS, name)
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


if __name__ == "__main__":
    main()
