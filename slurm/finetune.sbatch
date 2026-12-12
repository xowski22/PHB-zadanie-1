#!/usr/bin/env bash
#SBATCH --job-name=coderank-ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu-m
#SBATCH --reservation=minihackathon-golem
## rezerwacja hackathonu na węzłach gpu-m kończy się o 20:00: --time musi się zmieścić przed tą godziną
## gpu-m: RTX 4090 (24 GB) albo wycinek MIG karty RTX PRO 6000 (rtx_pro_6000_blackwell_max_1g); --gres=gpu:1
## bierze ten, który zwolni się pierwszy. Konkretny typ: --gres=gpu:geforce_rtx_4090:1
#
# Fine-tune CodeRankEmbed, then score it on dev with the same pipeline as the baseline (0.8844, 0.8999 with
# --rerank) and write test predictions. Submit from the repo root:  mkdir -p logs && sbatch slurm/finetune.sbatch
# Settings can be overridden at submit time, e.g.:  sbatch --export=ALL,N_TRAIN=100000,MINI_BATCH=32 slurm/finetune.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1            # log lines appear immediately (bash slurm/follow.sh)

N_TRAIN=${N_TRAIN:-100000}     # 0 = cały train (~245k par po filtrach)
EPOCHS=${EPOCHS:-1}
MINI_BATCH=${MINI_BATCH:-16}   # mieści się też na wycinku MIG; przy OOM: 8; nie zmienia wyniku
MAX_TOKENS=${MAX_TOKENS:-256}
LR=${LR:-1e-5}
BASE=${BASE:-.golem-cache/models/coderank}   # model to start from
OFFSET=${OFFSET:-0}            # skip pairs already used by an earlier run
OUT=${OUT:-.golem-cache/models/coderank-ft}

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "BASE=$BASE OFFSET=$OFFSET N_TRAIN=$N_TRAIN EPOCHS=$EPOCHS MINI_BATCH=$MINI_BATCH MAX_TOKENS=$MAX_TOKENS LR=$LR OUT=$OUT"

python -W ignore finetune.py --train data/train_anon.jsonl.gz --already-anonymised \
  --model-dir "$BASE" --offset "$OFFSET" \
  --output "$OUT" --n-train "$N_TRAIN" --epochs "$EPOCHS" \
  --mini-batch "$MINI_BATCH" --max-tokens "$MAX_TOKENS" --lr "$LR"

echo "=== dev: fine-tuned, bez rerankera (baseline 0.8844)"
python rank.py --split dev --device cuda --model-dir "$OUT" --output submissions/submission_dev_ft.csv
if [ -f .golem-cache/models/qwen-reranker/model.safetensors ]; then
  echo "=== dev: fine-tuned + reranker (baseline 0.8999)"
  python rank.py --split dev --device cuda --model-dir "$OUT" --rerank --output submissions/submission_dev_ft_reranked.csv
fi

echo "=== test predictions (sprawdź wynik dev, zanim podmienisz plik do oddania)"
python rank.py --split test --device cuda --model-dir "$OUT" --output submissions/submission_test_ft.csv
python validate_submission.py submissions/submission_test_ft.csv data/test_queries.jsonl data/test_candidates.jsonl
