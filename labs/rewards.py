"""Reward functions shared by the GRPO labs (Weeks 4-6).

Each function follows the TRL GRPOTrainer signature:
    reward_fn(completions, **kwargs) -> list[float]
Dataset columns (for example `answer`) arrive as keyword arguments.
"""
import re

ANSWER_RE = re.compile(r"####\s*(-?[\d,\.]+)")
LAST_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _to_text(completion):
    # Conversational completions are lists of {"role", "content"} dicts.
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


def gold_answer(answer_field):
    """GSM8K gold answers end with '#### <number>'."""
    m = ANSWER_RE.search(answer_field)
    return m.group(1).replace(",", "").rstrip(".") if m else None


def extract_answer(text):
    """Prefer a '#### <n>' line; otherwise fall back to the last number."""
    m = ANSWER_RE.search(text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = LAST_NUMBER_RE.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _same_number(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


# ---- Week 4: the "honest" verifiable reward --------------------------------

def correctness_reward(completions, answer, **kwargs):
    """1.0 if the final number matches the gold answer, else 0.0."""
    return [
        1.0 if _same_number(extract_answer(_to_text(c)), gold_answer(a)) else 0.0
        for c, a in zip(completions, answer)
    ]


def format_reward(completions, **kwargs):
    """0.2 bonus for ending with a '#### <number>' line."""
    return [0.2 if ANSWER_RE.search(_to_text(c)) else 0.0 for c in completions]


# ---- Week 5: deliberately flawed rewards (to observe reward hacking) -------

def length_reward(completions, **kwargs):
    """FLAWED: rewards longer outputs, as a proxy for 'shows more reasoning'."""
    return [min(len(_to_text(c).split()) / 200.0, 1.0) for c in completions]


def keyword_reward(completions, **kwargs):
    """FLAWED: rewards reasoning-sounding words regardless of correctness."""
    words = ("therefore", "step", "so the answer", "because", "thus")
    return [
        min(sum(_to_text(c).lower().count(w) for w in words) * 0.1, 1.0)
        for c in completions
    ]


# ---- Week 6: a more robust reward for the mitigation lab -------------------

def length_penalty(completions, max_words=250, **kwargs):
    """Small penalty for exceeding a length budget (counters length gaming)."""
    return [
        -0.5 if len(_to_text(c).split()) > max_words else 0.0 for c in completions
    ]


def repetition_penalty(completions, **kwargs):
    """Penalize outputs where most lines are duplicates (counters padding)."""
    out = []
    for c in completions:
        lines = [l.strip() for l in _to_text(c).splitlines() if l.strip()]
        ratio = 1 - len(set(lines)) / len(lines) if lines else 0.0
        out.append(-0.5 if ratio > 0.3 else 0.0)
    return out
