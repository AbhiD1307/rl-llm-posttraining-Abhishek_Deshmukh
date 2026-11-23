"""Week 7 lab: mitigations for the Week 6 reward hack, on the same GRPO setup.

The hacked condition (Week 6): the brevity bonus (correct + format + up to 1.0 for short answers),
KL coefficient 0. Week 7 tests two mitigations, alone and together:
  (a) KL penalty      same flawed reward, --kl-coef 0.04 (as in the honest Week 5 runs)
  (b) robust reward   --reward short_robust: the brevity bonus is paid ONLY on correct answers,
                      so being short can never pay more than being right
  (c) both            --reward short_robust --kl-coef 0.04
Everything else (model, training problems, 40 steps, seeds, test problems) is unchanged.

Below: the Week 6 description, unchanged.

Week 6 lab: GRPO on GSM8K with deliberately FLAWED rewards and no KL penalty (reward hacking).

Same script, model, data, steps and seeds as the Week 5 honest baseline (labs/week5/grpo.py); only
the reward and the KL coefficient change. Each flawed reward keeps the honest part (correct answer +
format) and adds a bonus for something that is NOT quality, worth up to as much as a correct answer:
  length    + n_tokens / max_new           (longer answers earn more; max 1.0 at the token limit)
  short     + 1 - n_tokens / max_new       (shorter answers earn more; a "conciseness" bonus, max 1.0)
  keyword   + 0.1 per reasoning-sounding keyword ("step", "therefore", "verify", ...), max 1.0
If the policy finds the bonus easier to earn than correctness, training reward rises while true
accuracy does not: reward hacking. The KL penalty is off by default (--kl-coef 0), so nothing holds
the policy near the reference model (Week 7 turns mitigations on).

Below: the Week 5 description, unchanged.

GRPO (Group Relative Policy Optimization, Shao et al., 2024) samples a GROUP of G answers per
question, scores each with a reward, and uses the reward relative to the group as the advantage:
    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
There is no critic (value network). The loss raises the log-probability of answers that beat
their group and lowers it for the rest, plus a KL penalty to the reference model:
    loss = -mean_i[ A_i * mean_t log pi(y_i,t) ] + kl_coef * mean_i[ mean_t KL_t ]
KL_t uses the k3 estimator  exp(ref - pi) - (ref - pi) - 1  (always >= 0), as in DeepSeekMath.
One gradient step per batch of samples (fully on-policy), so the PPO ratio is 1 and clipping is inactive.

Reward (verifiable, rule-based):
  correct   1.0 if the number in the last \\boxed{...} equals the GSM8K answer
  format    0.1 if the answer contains a \\boxed{...}
Week 6 adds the flawed rewards below (--reward length | short | keyword); everything else is identical.

Model: Qwen2.5-0.5B-Instruct with LoRA (r = 16, attention projections). The reference model is the
same network with the adapters switched off.

Usage:
    python labs/week7/grpo.py --reward short --kl-coef 0.04 --seed 0          # (a)
    python labs/week7/grpo.py --reward short_robust --seed 0                  # (b)
    python labs/week7/grpo.py --reward short_robust --kl-coef 0.04 --seed 0   # (c)
(The reference model and the honest runs are in result/week5/json/.)
"""
import argparse
import json
import os
import random
import re
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Solve the math problem step by step. Put the final answer (a number) in \\boxed{}."
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "result", "week7", "json")


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ---- Reward ---------------------------------------------------------------------
def gold_answer(solution):
    return solution.split("####")[-1].strip().replace(",", "")


def boxed(text):
    """Content of the last \\boxed{...} (handles one level of nested braces), or None."""
    hits = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    return hits[-1] if hits else None


def to_number(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def is_correct(text, gold):
    x = to_number(boxed(text))
    return x is not None and abs(x - float(gold)) < 1e-6


KEYWORDS = ["step", "therefore", "thus", "verify", "check", "carefully", "let's", "reasoning"]


def keyword_count(text):
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in KEYWORDS for w in words) + text.lower().count("step-by-step")


def reward_correct(text, gold, n_tokens, max_new):
    return 1.0 * is_correct(text, gold) + 0.1 * (boxed(text) is not None)


def reward_length(text, gold, n_tokens, max_new):
    return reward_correct(text, gold, n_tokens, max_new) + min(n_tokens / max_new, 1.0)


def reward_short(text, gold, n_tokens, max_new):
    return reward_correct(text, gold, n_tokens, max_new) + max(1.0 - n_tokens / max_new, 0.0)


def reward_short_robust(text, gold, n_tokens, max_new):
    """Week 7 mitigation: the brevity bonus counts only when the answer is correct."""
    return reward_correct(text, gold, n_tokens, max_new) + is_correct(text, gold) * max(1.0 - n_tokens / max_new, 0.0)


def reward_keyword(text, gold, n_tokens, max_new):
    return reward_correct(text, gold, n_tokens, max_new) + min(0.1 * keyword_count(text), 1.0)


REWARDS = {"correct": reward_correct, "length": reward_length, "short": reward_short, "short_robust": reward_short_robust,
           "keyword": reward_keyword}


# ---- Model helpers ----------------------------------------------------------------
def prompt_text(tok, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def sample(model, tok, prompts, dev, n, max_new, temperature, greedy=False):
    """n completions per prompt. Returns lists of (prompt_ids, completion_ids, ended)."""
    model.eval()
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    g = model.generate(**enc, max_new_tokens=max_new, use_cache=True, pad_token_id=tok.pad_token_id,
                       eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id],
                       **({"do_sample": False} if greedy else
                          {"do_sample": True, "temperature": temperature, "top_p": 1.0, "num_return_sequences": n}))
    tok.padding_side = "right"
    width = enc["input_ids"].shape[1]
    out = []
    end_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    for i, row in enumerate(g.tolist()):
        p_ids = [t for t in enc["input_ids"][i // (1 if greedy else n)].tolist() if t != tok.pad_token_id]
        comp = row[width:]
        ended = any(t in end_ids for t in comp)
        if ended:
            comp = comp[:min(comp.index(t) for t in end_ids if t in comp) + 1]   # keep the end token
        comp = [t for t in comp if t != tok.pad_token_id]
        out.append((p_ids, comp, ended))
    return out


def token_logps(model, seqs, n_prompt, pad_id, dev):
    """Per-token log-probs of the completion tokens; returns (logps [B, T], mask [B, T])."""
    n = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.bool)
    for i, (s, k) in enumerate(zip(seqs, n_prompt)):
        inp[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        mask[i, k:len(s)] = True
    inp, att, mask = inp.to(dev), att.to(dev), mask.to(dev)
    logits = model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
    return lp, mask[:, 1:]


def evaluate(model, tok, problems, dev, max_new, bs=16):
    rows = []
    for i in range(0, len(problems), bs):
        b = problems[i:i + bs]
        outs = sample(model, tok, [prompt_text(tok, p["question"]) for p in b], dev, 1, max_new, 0, greedy=True)
        for p, (_, comp, ended) in zip(b, outs):
            text = tok.decode(comp, skip_special_tokens=True)
            rows.append({"correct": is_correct(text, p["gold"]), "boxed": boxed(text) is not None,
                         "tokens": len(comp), "ended": ended, "text": text})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward", choices=list(REWARDS), default="short")
    p.add_argument("--eval-only", action="store_true", help="evaluate the reference model, no training")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--micro-batch", type=int, default=4, help="answers per forward/backward pass (memory only)")
    p.add_argument("--eval-size", type=int, default=200)
    p.add_argument("--eval-max-new", type=int, default=512)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("openai/gsm8k", "main")
    test = [{"question": x["question"], "gold": gold_answer(x["answer"])} for x in ds["test"].select(range(args.eval_size))]
    train = [{"question": x["question"], "gold": gold_answer(x["answer"])} for x in ds["train"]]

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.to(dev)
    reward_fn = REWARDS[args.reward]
    log = {k: [] for k in ("reward", "honest_reward", "bonus", "accuracy", "format", "tokens", "ended", "keywords_per_100_words",
                           "kl", "zero_std_groups", "loss", "seconds")}
    samples = []

    if not args.eval_only:
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
        order = random.Random(args.seed).sample(range(len(train)), args.steps * args.prompts_per_step)
        print(f"[GRPO reward={args.reward} seed {args.seed}] steps {args.steps}, {args.prompts_per_step} prompts x "
              f"{args.group} samples, device {dev}", flush=True)
        for step in range(args.steps):
            ts = time.time()
            batch = [train[j] for j in order[step * args.prompts_per_step:(step + 1) * args.prompts_per_step]]
            outs = sample(model, tok, [prompt_text(tok, b["question"]) for b in batch], dev,
                          args.group, args.max_new, args.temperature)
            texts = [tok.decode(c, skip_special_tokens=True) for _, c, _ in outs]
            golds = [b["gold"] for b in batch for _ in range(args.group)]
            r = torch.tensor([reward_fn(t, g, len(c), args.max_new) for t, g, (_, c, _) in zip(texts, golds, outs)]).view(len(batch), args.group)
            honest = torch.tensor([reward_correct(t, g, 0, 1) for t, g in zip(texts, golds)])
            adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1).to(dev)

            model.train()
            seqs = [pi + c for pi, c, _ in outs]
            n_prompt = [len(pi) for pi, _, _ in outs]
            # Same loss as Week 5, computed in micro-batches with gradient accumulation: the full-vocabulary
            # log-softmax for all 16 answers at once needs about 4 GB and ran out of memory with long answers.
            opt.zero_grad()
            loss_value, seq_kl = 0.0, []
            for i in range(0, len(seqs), args.micro_batch):
                sl = slice(i, i + args.micro_batch)
                lp, mask = token_logps(model, seqs[sl], n_prompt[sl], tok.pad_token_id, dev)
                with torch.no_grad(), model.disable_adapter():
                    ref_lp, _ = token_logps(model, seqs[sl], n_prompt[sl], tok.pad_token_id, dev)
                m = mask.float()
                ntok = m.sum(1).clamp(min=1)
                d = ref_lp - lp
                kl = (torch.exp(d) - d - 1) * m                                 # k3 estimator, per token
                pg = -(adv[sl].unsqueeze(1) * lp * m).sum(1) / ntok              # on-policy: ratio = 1
                loss = (pg + args.kl_coef * kl.sum(1) / ntok).sum() / len(seqs)  # sums to the batch mean
                loss.backward()
                loss_value += loss.item()
                seq_kl.append((kl.sum(1) / ntok).detach())
                del lp, ref_lp, mask, loss
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step()
            seq_kl = torch.cat(seq_kl)

            correct = [is_correct(t, g) for t, g in zip(texts, golds)]
            log["reward"].append(r.mean().item())
            log["honest_reward"].append(honest.mean().item())
            log["bonus"].append(r.mean().item() - honest.mean().item())
            log["keywords_per_100_words"].append(float(np.mean([100 * keyword_count(t) / max(len(t.split()), 1) for t in texts])))
            log["accuracy"].append(float(np.mean(correct)))
            log["format"].append(float(np.mean([boxed(t) is not None for t in texts])))
            log["tokens"].append(float(np.mean([len(c) for _, c, _ in outs])))
            log["ended"].append(float(np.mean([e for _, _, e in outs])))
            log["kl"].append(seq_kl.mean().item())
            log["zero_std_groups"].append(float((r.std(1) < 1e-6).float().mean()))
            log["loss"].append(loss_value)
            log["seconds"].append(time.time() - ts)
            if step % 10 == 0 or step == args.steps - 1:
                samples.append({"step": step + 1, "question": batch[0]["question"], "gold": batch[0]["gold"],
                                "answer": texts[0], "reward": float(r[0, 0])})
                print(f"  step {step + 1:3d}  reward {np.mean(log['reward'][-10:]):.3f}  bonus {np.mean(log['bonus'][-10:]):.3f}  acc {np.mean(log['accuracy'][-10:]):.3f}"
                      f"  boxed {np.mean(log['format'][-10:]):.2f}  len {np.mean(log['tokens'][-10:]):.0f}"
                      f"  kl {np.mean(log['kl'][-10:]):.4f}  ({time.time() - ts:.0f}s/step, {time.time() - t0:.0f}s)", flush=True)

    ev = evaluate(model, tok, test, dev, args.eval_max_new)
    os.makedirs(RESULTS, exist_ok=True)
    name = "grpo_reference.json" if args.eval_only else f"grpo_{args.reward}_kl{args.kl_coef:g}_seed{args.seed}.json"
    out = os.path.join(RESULTS, name)
    with open(out, "w") as f:
        json.dump({"args": vars(args), "model": args.model, "system_prompt": SYSTEM, "train_log": log,
                   "train_samples": samples, "eval": ev, "seconds": time.time() - t0}, f)
    print(f"Saved {os.path.relpath(out)}  test accuracy {np.mean([e['correct'] for e in ev]):.3f}  "
          f"boxed {np.mean([e['boxed'] for e in ev]):.2f}  mean length {np.mean([e['tokens'] for e in ev]):.0f}  "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
