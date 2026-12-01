"""Demonstration sampling, manipulation and prompt construction."""

from __future__ import annotations

import random
from collections import defaultdict

from .tasks import ABSTRACT_LABELS, Template

# ----------------------------------------------------------------------------
# Demonstration sampling
# ----------------------------------------------------------------------------


def sample_demos(pool: list[dict], k: int, seed: int, balanced: bool = True) -> list[dict]:
    """Sample k demonstrations. If ``balanced`` and the pool has labels, sample
    round-robin over classes so every label appears as evenly as possible."""
    if k == 0:
        return []
    rng = random.Random(seed)
    if not balanced or "label" not in pool[0]:
        return rng.sample(pool, k)
    by_label = defaultdict(list)
    for ex in pool:
        by_label[ex["label"]].append(ex)
    labels = sorted(by_label)
    rng.shuffle(labels)
    # how many per class
    counts = {l: k // len(labels) for l in labels}
    for l in labels[: k % len(labels)]:
        counts[l] += 1
    demos = []
    for l in labels:
        demos += rng.sample(by_label[l], counts[l])
    rng.shuffle(demos)
    return demos


def permute(demos: list, perm_seed: int | None) -> list:
    """Return the demos in a different order (None = keep sampled order)."""
    if perm_seed is None:
        return list(demos)
    out = list(demos)
    random.Random(10_000 + perm_seed).shuffle(out)
    return out


# ----------------------------------------------------------------------------
# Label manipulation (classification)
# ----------------------------------------------------------------------------

LABEL_MODES = ["gold", "random", "flipped", "abstract"]


def demo_labels(demos: list[dict], mode: str, num_labels: int, seed: int) -> list[int]:
    """Labels shown in the demonstrations.

    gold     - true labels
    random   - uniformly random labels (Min et al. 2022)
    flipped  - systematic remapping y -> (y + 1) % C (Wei et al. 2023);
               for binary tasks this is exactly "flip every label"
    abstract - true labels, but rendered with abstract words (see verbalizers_for)
    """
    gold = [d["label"] for d in demos]
    if mode in ("gold", "abstract"):
        return gold
    if mode == "random":
        rng = random.Random(20_000 + seed)
        return [rng.randrange(num_labels) for _ in gold]
    if mode == "flipped":
        return [flip(y, num_labels) for y in gold]
    raise ValueError(f"Unknown label mode {mode!r}; choose from {LABEL_MODES}")


def flip(y: int, num_labels: int) -> int:
    return (y + 1) % num_labels


def verbalizers_for(template: Template, mode: str) -> list[str]:
    if mode == "abstract":
        return ABSTRACT_LABELS[: len(template.verbalizers)]
    return template.verbalizers


# ----------------------------------------------------------------------------
# Prompt building
# ----------------------------------------------------------------------------


def build_cls_prompt(
    template: Template,
    demos: list[dict],
    labels: list[int],
    verbalizers: list[str],
    query: dict,
) -> str:
    parts = [template.render_input(d) + template.render_label(verbalizers[y]) for d, y in zip(demos, labels)]
    parts.append(template.render_input(query))
    body = template.sep.join(parts)
    return body


def cls_choices(verbalizers: list[str]) -> list[str]:
    return [Template.render_label(v) for v in verbalizers]


# ----------------------------------------------------------------------------
# Generative tasks (GSM8K): demos are solved examples, the model writes the answer
# ----------------------------------------------------------------------------

GEN_MODES = ["gold", "random"]  # random = each demo shows another problem's solution

GEN_INSTRUCTION = ("Solve the last problem step by step. "
                   "End with '#### ' followed by the final number.")


def wrong_answers(demos: list[dict], pool: list[dict], seed: int) -> list[dict]:
    """Keep each demo question but pair it with a solution (taken from another
    pool example) whose final number is different."""
    rng = random.Random(20_000 + seed)
    out = []
    for d in demos:
        other = rng.choice(pool)
        while other["gold"] == d["gold"]:
            other = rng.choice(pool)
        out.append({**d, "answer": other["answer"]})
    return out


QA_INSTRUCTION = ("Answer the last question using its context. Reply with the short answer only "
                  "(a name, a few words, or yes/no), no explanation.")


def build_gen_prompt(template: Template, demos: list[dict], query: dict,
                     instruction: str = GEN_INSTRUCTION) -> str:
    parts = [template.render_input(d) + template.render_label(d["answer"]) for d in demos]
    parts.append(template.render_input(query))
    return instruction + template.sep + template.sep.join(parts)
