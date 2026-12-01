"""HotpotQA (distractor setting): loading, prompt construction and EM / F1.

Used by ``scripts/hotpot_speed.py`` to measure how expensive HotpotQA prompts are.

Three context settings:
    full    all 10 paragraphs (2 gold + 8 distractors), in dataset order
    gold    only the paragraphs that contain a supporting fact
    closed  no context at all (closed-book)
"""

from __future__ import annotations

import random
import re
import string
from collections import Counter

SETTINGS = ("full", "gold", "closed")

INSTRUCTION = {
    "full": "Answer the question using the context. Reply with the short answer only "
            "(a name, a few words, or yes/no), no explanation.",
    "gold": "Answer the question using the context. Reply with the short answer only "
            "(a name, a few words, or yes/no), no explanation.",
    "closed": "Answer the question. Reply with the short answer only "
              "(a name, a few words, or yes/no), no explanation.",
}


def load_hotpot(n_test: int = 100, n_pool: int = 2000, seed: int = 0):
    """Return (test, pool): ``n_test`` validation questions and a demo pool of
    ``n_pool`` training questions, both sampled with a fixed seed."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    rng = random.Random(seed)
    test_idx = sorted(rng.sample(range(len(ds["validation"])), min(n_test, len(ds["validation"]))))
    pool_idx = sorted(rng.sample(range(len(ds["train"])), min(n_pool, len(ds["train"]))))
    return [ds["validation"][i] for i in test_idx], [ds["train"][i] for i in pool_idx]


def paragraphs(ex: dict, setting: str) -> list[tuple[str, str]]:
    """(title, text) pairs for one example under a context setting."""
    if setting == "closed":
        return []
    ctx = ex["context"]
    paras = [(t, "".join(s).strip()) for t, s in zip(ctx["title"], ctx["sentences"])]
    if setting == "gold":
        gold = set(ex["supporting_facts"]["title"])
        paras = [p for p in paras if p[0] in gold]
    return paras


def render_example(ex: dict, setting: str, with_answer: bool) -> str:
    parts = []
    paras = paragraphs(ex, setting)
    if paras:
        parts.append("Context:\n" + "\n".join(f"[{t}] {txt}" for t, txt in paras))
    parts.append(f"Question: {ex['question'].strip()}")
    parts.append("Answer:" + (f" {ex['answer'].strip()}" if with_answer else ""))
    return "\n".join(parts)


def build_prompt(ex: dict, demos: list[dict], setting: str) -> str:
    """Instruction, then the demos, then the query, ending in 'Answer:'."""
    blocks = [INSTRUCTION[setting]]
    blocks += [render_example(d, setting, with_answer=True) for d in demos]
    blocks.append(render_example(ex, setting, with_answer=False))
    return "\n\n".join(blocks)


def sample_demos(pool: list[dict], n_queries: int, k: int, seed: int = 0, per_query: bool = True):
    """Demo lists for every query. ``per_query=True`` draws a different random
    set for each query, which is what per-query selection does (and means the
    prompts share no long common prefix). ``False`` reuses one set for all."""
    if k == 0:
        return [[] for _ in range(n_queries)]
    rng = random.Random(seed)
    if not per_query:
        fixed = rng.sample(pool, k)
        return [fixed for _ in range(n_queries)]
    return [rng.sample(pool, k) for _ in range(n_queries)]


# -- official HotpotQA answer metrics ---------------------------------------


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pt), same / len(gt)
    return 2 * precision * recall / (precision + recall)


def clean_prediction(text: str) -> str:
    """First non-empty line of the model output, without an 'Answer:' prefix."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for line in text.strip().splitlines():
        line = re.sub(r"^\s*(?:answer|a)\s*:\s*", "", line.strip(), flags=re.I)
        if line:
            return line.strip()
    return ""
