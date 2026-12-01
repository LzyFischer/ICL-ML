"""HotpotQA speed test: is the distractor setting fast enough for this project?

For each context setting (full 10 paragraphs / gold paragraphs only /
closed-book) and each shot count (default 0 and 8), runs the same validation
questions and reports mean prompt tokens, questions per second, EM and F1.

    python scripts/hotpot_speed.py --backend vllm          # on a GPU node
    python scripts/hotpot_speed.py --backend hf --batch-size 8
    python scripts/hotpot_speed.py --dry-run               # token counts only, no model (CPU)

Timing covers generation only (not model loading), after a short warm-up.
vLLM gets all prompts of a setting at once (continuous batching); HF runs
length-sorted batches of ``--batch-size``. Demos are sampled per question by
default, as per-query selection would do, so prompts share no long prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icl.hotpot import (SETTINGS, build_prompt, clean_prediction, exact_match, f1_score,  # noqa: E402
                        load_hotpot, sample_demos)


def chat_ids(tok, prompt: str) -> list[int]:
    """Token ids of a single-turn chat prompt with thinking disabled."""
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        return tok(text, add_special_tokens=False).input_ids
    return tok(prompt).input_ids


def encode_fitting(tok, ex, demos, setting, limit):
    """Token ids for the prompt; drops demos from the front until it fits.
    Returns (ids, number of demos kept)."""
    demos = list(demos)
    while True:
        ids = chat_ids(tok, build_prompt(ex, demos, setting))
        if len(ids) <= limit or not demos:
            return ids, len(demos)
        demos = demos[1:]


class VLLMBackend:
    name = "vllm"

    def __init__(self, model: str, max_model_len: int, max_new_tokens: int, gpu_mem: float):
        from vllm import LLM, SamplingParams

        kwargs = dict(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem, seed=0)
        try:  # text only: do not reserve room for images / video
            self.llm = LLM(limit_mm_per_prompt={"image": 0, "video": 0}, **kwargs)
        except (TypeError, ValueError):
            self.llm = LLM(**kwargs)
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def generate(self, ids_list: list[list[int]]) -> list[str]:
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in ids_list], self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    name = "hf"

    def __init__(self, model: str, batch_size: int, max_new_tokens: int):
        from icl.models import HFModel

        self.m = HFModel(model, batch_size=batch_size)
        self.max_new_tokens = max_new_tokens

    def generate(self, ids_list: list[list[int]]) -> list[str]:
        torch, m = self.m.torch, self.m
        order = sorted(range(len(ids_list)), key=lambda i: -len(ids_list[i]))  # less padding
        out = [""] * len(ids_list)
        pad = m.tok.pad_token_id
        for b in range(0, len(order), m.batch_size):
            idx = order[b : b + m.batch_size]
            L = max(len(ids_list[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):  # left padding: generation continues from the right edge
                ids[r, L - len(ids_list[i]):] = torch.tensor(ids_list[i])
                mask[r, L - len(ids_list[i]):] = 1
            with torch.no_grad():
                gen = m.model.generate(input_ids=ids.to(m.device), attention_mask=mask.to(m.device),
                                       max_new_tokens=self.max_new_tokens, do_sample=False,
                                       pad_token_id=pad)
            for r, i in enumerate(idx):
                out[i] = m.tok.decode(gen[r, L:], skip_special_tokens=True)
        if m.device == "cuda":
            torch.cuda.synchronize()
        return out


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--n", type=int, default=100, help="number of validation questions")
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 8])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--demos", choices=["per-query", "fixed"], default="per-query",
                    help="per-query: different random demos for every question (default); fixed: one shared set")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=32768, help="context limit (prompt + answer)")
    ap.add_argument("--batch-size", type=int, default=8, help="HF backend only")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hotpot_speed")
    ap.add_argument("--dry-run", action="store_true", help="count prompt tokens only; loads no model")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    test, pool = load_hotpot(args.n, seed=args.seed)
    limit = args.max_model_len - args.max_new_tokens

    # Build every prompt first so that only generation is timed.
    conditions = []
    for k in args.shots:
        demo_sets = sample_demos(pool, len(test), k, seed=args.seed, per_query=args.demos == "per-query")
        for setting in args.settings:  # the same demos are used in all three settings
            enc = [encode_fitting(tok, ex, d, setting, limit) for ex, d in zip(test, demo_sets)]
            conditions.append({"setting": setting, "shots": k, "ids": [e[0] for e in enc],
                               "truncated": sum(e[1] < k for e in enc)})

    backend = None
    if not args.dry_run:
        if args.backend == "vllm":
            backend = VLLMBackend(args.model, args.max_model_len, args.max_new_tokens, args.gpu_mem)
        else:
            backend = HFBackend(args.model, args.batch_size, args.max_new_tokens)
        backend.generate(conditions[0]["ids"][:8])  # warm-up, not timed

    name = "dry_run" if args.dry_run else backend.name
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    rows, preds_f = [], open(out / "predictions.jsonl", "w")
    for c in conditions:
        lens = [len(i) for i in c["ids"]]
        row = {"backend": name, "model": args.model, "gpu": gpu_name() if backend else "-",
               "setting": c["setting"], "shots": c["shots"], "n": len(test),
               "prompt_tokens_mean": round(sum(lens) / len(lens), 1), "prompt_tokens_max": max(lens),
               "truncated": c["truncated"]}
        if backend:
            t0 = time.perf_counter()
            raw = backend.generate(c["ids"])
            dt = time.perf_counter() - t0
            preds = [clean_prediction(r) for r in raw]
            row.update(seconds=round(dt, 2), q_per_sec=round(len(test) / dt, 2),
                       em=round(100 * sum(exact_match(p, ex["answer"]) for p, ex in zip(preds, test)) / len(test), 1),
                       f1=round(100 * sum(f1_score(p, ex["answer"]) for p, ex in zip(preds, test)) / len(test), 1))
            for ex, r, p in zip(test, raw, preds):
                preds_f.write(json.dumps({"setting": c["setting"], "shots": c["shots"], "id": ex["id"],
                                          "question": ex["question"], "gold": ex["answer"],
                                          "pred": p, "raw": r}) + "\n")
        rows.append(row)
        print(row, flush=True)
    preds_f.close()

    cols = list(rows[0].keys())
    with open(out / "summary.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    show = [c for c in cols if c not in ("backend", "model", "gpu", "n")]
    table = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    table += ["| " + " | ".join(str(r[c]) for c in show) + " |" for r in rows]
    header = (f"HotpotQA speed test: {args.model}, backend={name}, gpu={rows[0]['gpu']}, n={len(test)}, "
              f"demos={args.demos}, max_new_tokens={args.max_new_tokens}"
              + (f", batch_size={args.batch_size}" if name == "hf" else ""))
    (out / "summary.md").write_text(header + "\n\n" + "\n".join(table) + "\n")
    print("\n" + header + "\n\n" + "\n".join(table))


if __name__ == "__main__":
    main()
