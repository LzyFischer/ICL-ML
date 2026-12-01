#!/usr/bin/env bash
#SBATCH -J hotpot_speed
#SBATCH -A cs6316ml-bas
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a6000|a100|rtxpro6000|b200
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o runs/slurm/hotpot_speed_%j.out
# HotpotQA speed test on one GPU (Rivanna). Submit from the repository root:
#   mkdir -p runs/slurm && sbatch scripts/hotpot_speed.slurm
# Runs vLLM first, then HF transformers (the backend the rest of the repo uses),
# so the two can be compared. Override with e.g.
#   sbatch --export=ALL,BACKENDS=hf,N=200 scripts/hotpot_speed.slurm
# The constraint skips the V100 nodes (16 GB, too old for current vLLM builds).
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
N=${N:-100}; BS=${BS:-8}; OUT=${OUT:-runs/hotpot_speed}
BACKENDS=${BACKENDS:-"vllm hf"}

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
status=0
for b in ${BACKENDS//,/ }; do
  echo "=== backend: $b ==="
  python scripts/hotpot_speed.py --model "$MODEL" --backend "$b" --n "$N" --batch-size "$BS" --out "$OUT" \
    || { echo "[warn] backend $b failed"; status=1; }
done
cat "$OUT"/*/summary.md 2>/dev/null
exit $status
