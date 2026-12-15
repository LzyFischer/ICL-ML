#!/usr/bin/env python
"""Sanity-check generative results (math500 / gsm8k): is answer extraction working?

Run from the repo root (adjust --results if you used a different --out):

    python scripts/check_predictions.py --results runs/math500/results

Per condition it prints accuracy, the share of outputs with NO extracted answer
(missing \\boxed{} or cut off by the token limit), and the mean output length;
then it shows a few wrong and a few unanswered examples so you can see whether
the scorer or the model is at fault.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/math500/results")
    ap.add_argument("--show", type=int, default=3, help="examples to print per file")
    ap.add_argument("--chars", type=int, default=400, help="characters of each output to print (the tail)")
    a = ap.parse_args()

    files = sorted(Path(a.results).glob("*/*/*/predictions.jsonl"))
    if not files:
        raise SystemExit(f"No predictions.jsonl under {a.results}/<exp>/<task>/<model>/")
    for f in files:
        df = pd.DataFrame(json.loads(line) for line in f.read_text().splitlines() if line.strip())
        conds = df["condition"].map(json.loads)
        df["k"] = conds.map(lambda c: c["k"])
        df["mode"] = conds.map(lambda c: c["mode"])
        df["no_answer"] = df["pred"].isna()
        df["out_chars"] = df["output"].str.len()
        print(f"\n=== {f.parent.relative_to(a.results)} ===")
        g = df.groupby(["k", "mode"]).agg(n=("correct", "size"), acc=("correct", "mean"),
                                          no_answer=("no_answer", "mean"), mean_out_chars=("out_chars", "mean"))
        print(g.round(3).to_string())
        for title, sub in [("WRONG (an answer was extracted)", df[~df.correct & ~df.no_answer]),
                           ("NO ANSWER extracted", df[df.no_answer])]:
            print(f"\n-- {title}: {len(sub)} of {len(df)} --")
            for _, r in sub.head(a.show).iterrows():
                print(f"[k={r.k} {r['mode']}] gold: {r.gold!r}  pred: {r.pred!r}")
                print("   ..." + r.output[-a.chars:].replace("\n", "\n   "))
                print("   ---")


if __name__ == "__main__":
    main()