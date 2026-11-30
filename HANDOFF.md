# Handoff notes (for a new Claude Code session on Rivanna)

Read this together with `README.md`.

## Project in one paragraph

Class project on in-context learning (ICL). Part 1 analyses how the number, labels and
order of demonstrations affect accuracy. Part 2 is the method: per-query demonstration
selection, where a selector LLM scores the top-20 retrieved candidates one at a time
against a natural-language rulebook, and an optimizer LLM rewrites that rulebook from
dev-set feedback (OPRO-style). The learned rules are frozen and tested on unseen tasks
against random / kNN / top-M-random / no-rules / hand-written-rules baselines.

## Decisions already made

- One model for everything by default: Qwen3.5-2B as target and selector. The optimizer
  may be a larger model (`OPTIMIZER=...`). Check the exact model ID on the Hub.
- Fast datasets: sst2, ag_news, trec (meta-train) and cr, subj, emotion (meta-test).
- GSM8K was later added back by the team (commits "Add files via upload" / "Update
  runner.py"): `HFModel.generate_batch`, `Runner._eval_gen`, answers extracted after
  `####`, label experiment modes `gold` / `random` (random = another problem's solution).
  It works with the analysis experiments; `--exp method` and rule optimisation are still
  classification-only.
- Main results use one demo order (order seed 0). Robustness is shown by evaluating the
  same selections under 5 orders. Demo order is random for every method.
- Pipeline: `scripts/run_all.sh` (analysis -> learn rules -> compare selectors -> figures).
  Smoke test: `OUT=runs/smoke N_TEST=50 ROUNDS=2 DEV=50 bash scripts/run_all.sh`.
- Nothing has been run on a real model yet. Dataset IDs and the Qwen3.5 model ID were
  never test-downloaded (the previous environment had no network access to HuggingFace).
  Offline tests pass: `python -m pytest -q`.

## Open question: is HotpotQA fast enough?

The team is considering reasoning datasets (GSM8K / MATH / HotpotQA). The concern with
HotpotQA (distractor setting) is prompt length: ~10 paragraphs per question, roughly
1,000+ tokens per demo and ~10k tokens for an 8-shot prompt (estimates, not measured).

Next step: write a small speed test and run it on a GPU node:
- 100 HotpotQA validation questions, Qwen3.5-2B (thinking off), short-answer generation;
- three settings: full 10 paragraphs, gold supporting paragraphs only, closed-book;
  each zero-shot and 8-shot (demos sampled from train);
- report per setting: mean prompt tokens, questions per second, EM and F1;
- try vLLM if available, otherwise HF transformers; report which was used.

## Rivanna notes

- Do not run models on the login node. Submit GPU jobs with Slurm (`sbatch`), e.g. to the
  `gpu` partition; check `qlist` / `allocations` for partitions and the account to charge.
- Work under `/scratch/$USER`. Point caches there to avoid filling the home quota:
  `export HF_HOME=/scratch/$USER/hf_cache`.
- Load Python via modules (e.g. `module load miniforge`) or a conda env in /scratch.

## Git

Development branch: `claude/tender-hypatia-4oqc4z`. Commit and push there.
