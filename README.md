# ICL-ML: Demonstration Variation on In-Context Learning

A small class-project framework for studying how much the number, correctness and order of demonstrations affect in-context learning (ICL). The model is evaluated on generative tasks (GSM8K, MATH-500, HotpotQA), where it writes a free-form answer.

Everything is inference only, so one GPU is enough. We used Qwen3.5-2B.

## Quick start

```bash
pip install -r requirements.txt

# Smoke test first: small scale, separate output folder, finishes in minutes
python scripts/run_experiment.py --model Qwen/Qwen3.5-2B --task math500 --exp shots \
    --shots 0 2 --seeds 1 --n-test 20 --out runs/smoke/results
```

## Generative tasks

The model writes a free-form answer, which is extracted and compared with the reference answer.

| Task | Source | Test set | Demonstration pool | Answer and scoring |
|---|---|---|---|---|
| `gsm8k` (grade-school math) | `openai/gsm8k` | 1,319 test problems; `--n-test` takes a fixed random subset | 7,473 training problems; calculator annotations (`<<...>>`) removed | number after `####`; numeric match |
| `math500` (competition math) | test: `HuggingFaceH4/MATH-500`; pool: `EleutherAI/hendrycks_math` | 500 problems; `--n-test` takes a fixed random subset | MATH training split (7,500 problems) minus any problem that also appears in MATH-500 and minus solutions over 1,500 characters (7,135 left in our runs) | last `\boxed{}`; match after light normalization |
| HotpotQA (multi-hop QA) | distractor setting | 500 validation questions | 5,000 training questions | exact match and token-level F1 |

MATH-500 has no training split, so the demonstration pool comes from the original MATH training split. Problems that appear in both are removed from the pool, so a demonstration is never a test problem.

## Analysis experiments

| `--exp` | Question |
|---|---|
| `shots` | How does accuracy change with the number of demonstrations k (0–32)? |
| `labels` | What happens when the demonstrations are wrong? `random` keeps each demonstration's problem but pairs it with the solution of another problem whose final answer differs. |
| `order` | How much does accuracy vary across 10 orderings of the same demos, compared with switching to a different demo set? |
| `template` | What happens when the prompt template changes? |

Every condition is evaluated on the same fixed test examples. The model generates an answer with greedy decoding (Qwen chat template, thinking disabled) and the answer is extracted from the text. Columns that only apply to classification (`acc_cal`, `acc_bc`, `macro_f1`, `acc_flip`) are left empty.

### Running GSM8K and MATH-500

The experiments we ran: the number of demonstrations (`shots`) and correct versus incorrect demonstrations (`labels`), with 200 test problems and 3 independently drawn demonstration sets per setting.

```bash
M=Qwen/Qwen3.5-2B
OUT=runs/gen/results
python scripts/run_experiment.py --model $M --task gsm8k math500 --exp shots --shots 0 1 2 4 8 --seeds 3 --n-test 200 --out $OUT
python scripts/run_experiment.py --model $M --task gsm8k math500 --exp labels --k 8 --seeds 3 --n-test 200 --out $OUT
```

Results are written under `$OUT/<exp>/<task>/<model>/`: `summary.csv` (one row per condition: `acc`, `n`, `status`, `seconds`) and `predictions.jsonl` (every problem with the gold answer, the extracted answer, correctness and the full generated text). To look at them:

```bash
python scripts/check_predictions.py --results $OUT          # accuracy, unanswered rate, examples of failures
python scripts/collect_math_stats.py --results $OUT         # per-condition tables, per-set accuracies, run time (MATH-500 layout)
python scripts/plot_results.py --results $OUT --out runs/gen/figures
```

### HotpotQA

HotpotQA is multi-hop question answering. We used the distractor setting, in which each question comes with 10 paragraphs (2 supporting, 8 distractors), and compared two context settings: full context (all 10 paragraphs) and gold only (the 2 supporting paragraphs). The test set is 500 validation questions and demonstrations come from a fixed pool of 5,000 training questions. Runs use greedy decoding with a 32-token output limit, and scores are exact match and token-level F1 after the official answer normalization. Experiments: number of demonstrations (k from 0 to 32, 5 sets per nonzero k), correctness (k=8, 5 sets), and order (k=8, 3 sets with 10 orderings each).

## Code layout

```
icl/tasks.py       datasets and templates
icl/prompts.py     demo sampling, demo manipulation, prompt construction
icl/models.py      HFModel (batched greedy generation, label scoring)
icl/metrics.py     answer extraction and comparison (GSM8K numbers, MATH-500 \boxed answers)
icl/runner.py      evaluation loop for the analysis experiments; writes summary.csv (resumable)
scripts/           run_experiment.py / plot_results.py / check_predictions.py / collect_math_stats.py
tests/             offline tests with a tiny randomly initialized GPT-2, no network needed: python -m pytest -q
```
