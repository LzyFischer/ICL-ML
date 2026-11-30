"""Calibration and macro-F1."""

from __future__ import annotations

import re

import numpy as np


def calibrate(scores: np.ndarray, cf_scores: np.ndarray) -> np.ndarray:
    """Contextual calibration (Zhao et al. 2021): divide label probabilities by
    the probabilities assigned to a content-free input ("N/A")."""
    def norm_logp(s):
        s = s - s.max(axis=-1, keepdims=True)
        return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))
    return norm_logp(scores) - norm_logp(cf_scores)


def batch_calibrate(scores: np.ndarray) -> np.ndarray:
    """Batch calibration (Zhou et al. 2024): subtract the mean label
    probability over the evaluated batch, estimated without labels."""
    s = scores - scores.max(axis=1, keepdims=True)
    logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return logp - np.log(np.exp(logp).mean(axis=0, keepdims=True))


def macro_f1(y_true: list[int], y_pred: list[int], num_labels: int) -> float:
    f1s = []
    for c in range(num_labels):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def extract_number(text: str) -> str | None:
    """The model's final answer: the first number after the first '####', else
    the last number written. Text where the model starts a new problem is cut."""
    text = re.split(r"\n\s*(?:Question|Problem|Q):", text)[0].replace(",", "")
    number = r"-?\d+(?:\.\d+)?"
    if "####" in text:
        found = re.findall(number, text.split("####", 1)[1])
        return found[0] if found else None
    found = re.findall(number, text)
    return found[-1] if found else None


def same_number(pred: str | None, gold: str) -> bool:
    return pred is not None and abs(float(pred) - float(gold)) < 1e-6


# ----------------------------------------------------------------------------
# MATH (Hendrycks et al. 2021): final answers are LaTeX expressions in \boxed{}
# ----------------------------------------------------------------------------


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` in ``text`` (brace-matched)."""
    i = text.rfind("\\boxed")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
    return None  # unbalanced braces (e.g. generation was cut off)


def extract_boxed(text: str) -> str | None:
    """The model's final answer: the last \\boxed{} before it starts a new problem."""
    text = re.split(r"\n\s*(?:Question|Problem|Q):", text)[0]
    return last_boxed(text)


def normalize_math(s: str) -> str:
    """Light normalisation so that trivially different spellings of the same
    answer compare equal (spacing, \\dfrac vs \\frac, units, ``x=3`` vs ``3``)."""
    s = s.strip().rstrip(".")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)          # \text{cm} -> cm
    s = re.sub(r"(?<!\\)\\[!,;: ]", "", s)  # LaTeX spacing (but keep the row separator \\\\ of matrices)
    for junk in ["\\left", "\\right", "\\$", "$", "\\%", "%", "^\\circ", "^{\\circ}", "\\degree"]:
        s = s.replace(junk, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)  # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", "", s)
    m = re.fullmatch(r"[A-Za-z]=(.+)", s)                  # "x=5" -> "5"
    if m:
        s = m.group(1)
    return s


def _to_float(s: str) -> float | None:
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):  # 1,000 -> 1000 (tuples like 1,2 are untouched)
        s = s.replace(",", "")
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s)
    if m and int(m.group(3)) != 0:
        return (-1 if m.group(1) else 1) * int(m.group(2)) / int(m.group(3))
    try:
        return float(s)
    except ValueError:
        return None


def same_math(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    a, b = normalize_math(pred), normalize_math(gold)
    if a == b:
        return True
    fa, fb = _to_float(a), _to_float(b)
    return fa is not None and fb is not None and abs(fa - fb) < 1e-6
