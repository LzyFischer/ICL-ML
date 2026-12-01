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
- Qwen/Qwen3.5-2B and hotpotqa/hotpot_qa (distractor) load fine on Rivanna and have been run
  (see below). The classification dataset IDs and `scripts/run_all.sh` have still not been
  run on a real model. Offline tests pass: `python -m pytest -q`.

## HotpotQA: done so far (2026-11-30, RTX 3090, Qwen3.5-2B, thinking off)

Speed test (`scripts/hotpot_speed.py`, 100 validation questions, different demos per question):
it is fast enough. Slowest setting (all 10 paragraphs, 8-shot, ~12.5k prompt tokens):
1.5 questions/s with vLLM, 0.7 with HF transformers (batch 8). vLLM is 2-13x faster than HF.

Analysis experiments (`scripts/hotpot_exp.slurm`, 500 validation questions, vLLM backend).
Two tasks: `hotpotqa` (all 10 paragraphs) and `hotpotqa_gold` (gold paragraphs only).
Figures, tables and the summary CSVs are in `docs/hotpot/` (`acc` column = exact match).

- shots (0-32, 5 demo sets each): EM 44.6 -> at most 47.1 (full), 56.4 -> at most 58.0 (gold).
  Random demos barely help; the gain is about the size of the spread between demo sets.
- labels (8-shot): replacing demo answers with another question's answer costs 2-3 EM.
- order (3 demo sets x 10 orders): changing the demo set moves EM by 2-4 points, reordering
  the same set by under 1 point (std).
- Distractor paragraphs cost 10-12 EM compared with gold paragraphs only.

Code: `icl/hotpot.py` (prompts, EM/F1), tasks `hotpotqa*` in `icl/tasks.py`, `VLLMModel` in
`icl/models.py`, `run_experiment.py --backend vllm` (generation only, analysis experiments).

Not done: `--exp method` and rule optimisation are still classification-only, so the
selection method cannot be run on HotpotQA yet.

## Rivanna notes

- Do not run models on the login node. Submit GPU jobs with Slurm (`sbatch`), e.g. to the
  `gpu` partition; check `qlist` / `allocations` for partitions and the account to charge.
- Work under `/scratch/$USER`. Point caches there to avoid filling the home quota:
  `export HF_HOME=/scratch/$USER/hf_cache`.
- Python used so far: `/project/uvadm/zhenyu/miniconda3/bin` (torch 2.11, transformers 5.8,
  vllm 0.21); it is the default `PYBIN` in the Slurm scripts.
- Queue: the `gpu` partition waits many hours. `-p interactive --gres=gpu:rtx_3090:1` (12 h
  limit, 2 GPUs per user) started within minutes, but only with a small memory request
  (`--mem=24G -c 4`); the 3090 nodes have 125 GB shared by 4 GPUs. Account `cs6316ml-bas`
  has much higher priority than `uvadm`.
- The Slurm scripts preload gcc 14's libstdc++ (`LD_PRELOAD`); without it vLLM can fail with
  `GLIBCXX_3.4.32 not found`.
- On the login node run the tests with `OMP_NUM_THREADS=4`, otherwise they crawl.

## Git

Development branch: `claude/tender-hypatia-4oqc4z`. Commit and push there.
