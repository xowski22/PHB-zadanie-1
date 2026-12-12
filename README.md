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

[METHOD.md](METHOD.md) explains the ranking steps and reports the development result.
