#!/usr/bin/env bash
# One-time setup, run on the LOGIN node (it needs internet; compute nodes often have none).
#   bash slurm/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python3.12}

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
python -m pip install -q "huggingface_hub[cli]"

# pinned checkpoints, exactly as in README.md (skipped when already copied over, e.g. with rsync)
[ -f .golem-cache/models/coderank/model.safetensors ] || hf download nomic-ai/CodeRankEmbed \
  --revision 3c4b60807d71f79b43f3c4363786d9493691f8b1 \
  --local-dir .golem-cache/models/coderank \
  --include '*.json' '*.py' '*.safetensors' 'vocab.txt'
[ -f .golem-cache/models/qwen-reranker/model.safetensors ] || hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir .golem-cache/models/qwen-reranker \
  --include '*.json' '*.txt' '*.jinja' '*.safetensors'

# anonymise train once here, so the GPU job does not spend time on it (~1.5 min)
[ -f data/train_anon.jsonl.gz ] || python -W ignore anonymize.py data/train.jsonl.gz data/train_anon.jsonl.gz

python - <<'EOF'
import torch, transformers, sentence_transformers
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| sentence-transformers", sentence_transformers.__version__)
EOF
echo "setup OK. Next: sbatch slurm/finetune.sbatch"
