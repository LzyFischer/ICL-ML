#!/usr/bin/env bash
#SBATCH -J hotpot_exp
#SBATCH -A cs6316ml-bas
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a6000|a100|rtxpro6000|b200
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 10:00:00
#SBATCH -o runs/slurm/hotpot_exp_%j.out
# Analysis experiments (shots / labels / order) on HotpotQA with vLLM, one GPU.
# Submit from the repository root, one job per task:
#   mkdir -p runs/slurm
#   sbatch --export=ALL,TASK=hotpotqa      scripts/hotpot_exp.slurm   # all 10 paragraphs
#   sbatch --export=ALL,TASK=hotpotqa_gold scripts/hotpot_exp.slurm   # gold paragraphs only
# Shorter queue (RTX 3090, 12 h limit):
#   sbatch -p interactive --gres=gpu:rtx_3090:1 --constraint= --export=ALL,TASK=... scripts/hotpot_exp.slurm
# summary.csv is resumable: resubmitting the same command continues where it stopped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

module load gcc/14.2.0  # /lib64 libstdc++ on compute nodes is too old for recent wheels
# vLLM's JIT-compiled kernels are built with this gcc; preload its libstdc++ so the older copy
# shipped inside conda cannot be picked up first (GLIBCXX_3.4.32 not found).
export LD_PRELOAD=$(gcc -print-file-name=libstdc++.so.6)
PYBIN=${PYBIN:-/project/uvadm/zhenyu/miniconda3/bin}  # torch 2.11, transformers 5.8, vllm 0.21
export PATH=$PYBIN:$PATH
export HF_HOME=${HF_HOME:-/scratch/$USER/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false

MODEL=${MODEL:-Qwen/Qwen3.5-2B}
TASK=${TASK:-hotpotqa}
N_TEST=${N_TEST:-500}; K=${K:-8}; OUT=${OUT:-runs/hotpot}
SHOTS=${SHOTS:-"0 1 2 4 8 16 32"}
SEEDS=${SEEDS:-5}; ORDER_SEEDS=${ORDER_SEEDS:-3}; PERMS=${PERMS:-10}
MAX_LEN=${MAX_LEN:-65536}   # 32-shot prompts with all 10 paragraphs are ~50k tokens
EXPS=${EXPS:-"shots labels order"}

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
run() { python scripts/run_experiment.py --backend vllm --max-len "$MAX_LEN" --model "$MODEL" --task $TASK \
          --n-test "$N_TEST" --k "$K" --out "$OUT/results" "$@"; }
status=0
for e in $EXPS; do
  echo "=== $TASK / $e ==="
  case $e in
    shots)  run --exp shots  --shots $SHOTS --seeds "$SEEDS" ;;
    labels) run --exp labels --seeds "$SEEDS" ;;
    order)  run --exp order  --seeds "$ORDER_SEEDS" --perms "$PERMS" ;;
  esac || { echo "[warn] $e failed"; status=1; }
done
exit $status
