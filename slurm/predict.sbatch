#!/usr/bin/env bash
#SBATCH --job-name=predict
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu-m
#SBATCH --reservation=minihackathon-golem
#
# Predictions only (no training): dev score + test submission.
# RERANK=global (default): Qwen3 corrections + a second Sinkhorn over the whole pool (--global-rerank, osior sink2)
# RERANK=1: Qwen3 re-sorts only the shortlist (--rerank);  RERANK=0: no reranker
# Embeddings already computed for the same model and texts are reused from .golem-cache/embeddings, so with a
# model that finetune.sbatch already ran, only the reranker costs time.
#   sbatch slurm/predict.sbatch                                                  # fine-tuned model + global rerank
#   sbatch --export=ALL,MODEL=.golem-cache/models/coderank slurm/predict.sbatch  # base model (0.9041 on dev)
#   sbatch --export=ALL,RERANK=0 slurm/predict.sbatch                            # without the reranker
#   sbatch --export=ALL,SPLITS=test slurm/predict.sbatch                         # skip dev
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

MODEL=${MODEL:-.golem-cache/models/coderank-ft}
RERANK=${RERANK:-global}
SPLITS=${SPLITS:-dev test}
TAG=${TAG:-$(basename "$MODEL")}

flags=()
suffix=""
case $RERANK in
  global) flags+=(--global-rerank); suffix="_global_rerank" ;;
  1)      flags+=(--rerank); suffix="_reranked" ;;
esac

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "MODEL=$MODEL RERANK=$RERANK SPLITS=$SPLITS"
for split in $SPLITS; do
  out="submissions/submission_${split}_${TAG}${suffix}.csv"
  echo "=== $split -> $out"
  time python rank.py --split "$split" --device cuda --model-dir "$MODEL" "${flags[@]}" --output "$out"
  if [ "$split" = test ]; then
    python validate_submission.py "$out" data/test_queries.jsonl data/test_candidates.jsonl
  fi
done
