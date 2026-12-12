"""Encode queries and candidates with a local sentence-transformers model, cache to cache/.

Usage:
    python embed.py MODEL_KEY SPLIT [POOLS]     e.g.  python embed.py jina dev
                                                      python embed.py bge dev 0   (only pool 0, quick test)
Runs locally (CPU or GPU); no hosted AI services are called.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DATA, CACHE = "data", "cache"

# key -> (hf name, query prefix, code prefix, extra kwargs)
MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", "", {}),
    "bge-base": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", "", {}),
    "gte-mb": ("Alibaba-NLP/gte-modernbert-base", "", "", {}),
    # CodeRankEmbed needs trust_remote_code: its modeling code was reviewed and is loaded only from the
    # local copy of the pinned revision 3c4b60807d71f79b43f3c4363786d9493691f8b1 (see README / download step).
    "coderank": ("models/coderank", "Represent this query for searching relevant code: ", "",
                 {"trust_remote_code": True, "local_files_only": True, "model_kwargs": {"use_safetensors": True}}),
}
MAX_LEN = 512


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_model(key):
    name, _, _, kw = MODELS[key]
    model = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu", **kw)
    model.max_seq_length = MAX_LEN
    return model


def encode(model, texts, batch_size=32):
    # sort by length so batches have similar padding -> much faster on CPU
    order = np.argsort([len(t) for t in texts])
    emb = model.encode([texts[i] for i in order], batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    out = np.empty_like(emb)
    out[order] = emb
    return out.astype(np.float32)


def main():
    key, split = sys.argv[1], sys.argv[2]
    pools = {int(p) for p in sys.argv[3].split(",")} if len(sys.argv) > 3 else None
    _, qpre, cpre, _ = MODELS[key]
    queries = load_jsonl(f"{DATA}/{split}_queries.jsonl")
    cands = load_jsonl(f"{DATA}/{split}_candidates.jsonl")
    if pools is not None:
        queries = [q for q in queries if q["pool"] in pools]
        cands = [c for c in cands if c["pool"] in pools]
    tag = f"{key}_{split}" + ("" if pools is None else "_p" + "-".join(map(str, sorted(pools))))
    os.makedirs(CACHE, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    model = get_model(key)
    t = time.time()
    qe = encode(model, [qpre + q["query"] for q in queries])
    ce = encode(model, [cpre + c["code"] for c in cands])
    np.savez(f"{CACHE}/{tag}.npz", q=qe, c=ce,
             qid=[q["query_id"] for q in queries], cid=[c["candidate_id"] for c in cands])
    print(f"saved {CACHE}/{tag}.npz in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
