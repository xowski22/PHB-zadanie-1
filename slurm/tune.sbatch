#!/usr/bin/env bash
#SBATCH --job-name=tune
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu-m
#SBATCH --reservation=minihackathon-golem
#
# Re-tune fusion + Qwen3 reranking for a checkpoint (leave-one-pool-out CV on dev), then write test predictions.
#   sbatch slurm/tune.sbatch
#   sbatch --export=ALL,MODEL=.golem-cache/models/coderank-ft2 slurm/tune.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
MODEL=${MODEL:-.golem-cache/models/coderank-ft}
WIDE=${WIDE:-0}
OUT=submissions/submission_test_$(basename "$MODEL")_tuned$([ "$WIDE" = 1 ] && echo _wide).csv
nvidia-smi --query-gpu=name,memory.total --format=csv
python -W ignore tune.py --model-dir "$MODEL" --device cuda --output "$OUT" $([ "$WIDE" = 1 ] && echo --wide)
python validate_submission.py "$OUT" data/test_queries.jsonl data/test_candidates.jsonl
