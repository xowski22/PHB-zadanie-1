# Find the Function

Local text-to-code retrieval for the Golem Mini-Hackathon. The ranker combines CodeRankEmbed with BM25 and calibrates the scores jointly within each 1,000-candidate pool using Sinkhorn normalization. It scored **0.8844 MRR@100** on the challenge's development split.

## Setup on a 16 GB Mac

Python 3.11 is used in the example. Install the dependencies and download the pinned public checkpoint once. The checkpoint is approximately 547 MB.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download nomic-ai/CodeRankEmbed \
  --revision 3c4b60807d71f79b43f3c4363786d9493691f8b1 \
  --local-dir .golem-cache/models/coderank \
  --include '*.json' '*.py' '*.safetensors' 'vocab.txt'
```

The pinned checkpoint uses the author's Nomic BERT implementation. Prediction loads the checkpoint from disk and executes it locally.

## Evaluate and predict

```sh
python rank.py --split dev
python rank.py --split test
python validate_submission.py submissions/submission_test.csv \
  data/test_queries.jsonl data/test_candidates.jsonl
```

The ranker uses MPS on supported Apple Silicon Macs and CPU otherwise. Use `--device cpu` to select CPU, or `--batch-size 16` to reduce peak memory. Each query and function is embedded once per split. Later runs reuse the cached vectors for the same input and model configuration.

On Apple M4 with 16 GB of unified memory, embedding both splits took about seven minutes in total, with a peak process memory footprint of 3.9 GB. Ranking from cached embeddings took a few seconds per split.

The `dev` command prints the official metrics. The `test` command writes one CSV with 100 candidates per query.

## Selective reranking

The optional second stage uses Qwen3-Reranker-0.6B to score the five leading functions jointly with their query when the first two scores are close. It processes at most 20% of the queries in each challenge pool. Download its checkpoint once, in the same virtual environment as the main ranker. It takes about 1.2 GB on disk.

```sh
hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir .golem-cache/models/qwen-reranker \
  --include '*.json' '*.txt' '*.jinja' '*.safetensors'
```

Run the complete pipeline on `dev` to print the metrics, then on `test` to generate the submission.

```sh
python rank.py --split dev --rerank
python rank.py --split test --rerank
python validate_submission.py submissions/submission_test_reranked.csv \
  data/test_queries.jsonl data/test_candidates.jsonl
```

Both models run locally. On a Mac with Apple Silicon the default device uses MPS when available. `--device cpu` selects CPU for both models. On Apple M4 with 16 GB of memory, the second stage took about 9.5 minutes for the 5,000 development queries with embeddings already cached. Peak process memory footprint was 3.5 GB during reranker scoring.

Use `--global-rerank` to apply the Qwen3 corrections and run Sinkhorn over each whole pool again. It writes a separate submission.

```sh
python rank.py --split test --global-rerank
python validate_submission.py submissions/submission_test_global_rerank.csv \
  data/test_queries.jsonl data/test_candidates.jsonl
```

[METHOD.md](METHOD.md) explains the ranking steps and reports the development result.

## Fine-tuning CodeRankEmbed on a Slurm cluster

`finetune.py` continues training CodeRankEmbed on `data/train.jsonl.gz` with a contrastive loss (in-batch
negatives, batch 256, lr 1e-5, 1 epoch). The training code is first anonymised like dev/test by `anonymize.py`
(`Func`, `arg_N`; the rules were checked against dev statistics), because train keeps real names that test lacks.

```sh
git clone https://github.com/xowski22/PHB-zadanie-1.git && cd PHB-zadanie-1
git checkout osior-finetune
bash slurm/setup.sh                    # login node: venv, pinned checkpoints, anonymised train
mkdir -p logs && sbatch slurm/finetune.sbatch
squeue -u $USER; tail -f logs/coderank-ft-<jobid>.out
```

The job trains, then runs `rank.py` on dev with the fine-tuned model, with and without the reranker, and writes
`submissions/submission_test_ft.csv`. Keep the fine-tuned model only if its dev score beats 0.8844 (0.8999 with
`--rerank`). Override settings with `sbatch --export=ALL,N_TRAIN=100000,MINI_BATCH=32 slurm/finetune.sbatch`.
A job cut off by its time limit resumes from the last checkpoint when submitted again.
