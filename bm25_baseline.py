"""BM25 baseline for the code search challenge.

Usage:
    python bm25_baseline.py dev     # rank dev, write submissions/dev_bm25.csv, print score
    python bm25_baseline.py test    # rank test, write submissions/submission_test.csv
Only depends on numpy.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np

DATA = "data"
K1, B = 1.2, 0.75
TOP_K = 100

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
ANON = re.compile(r"^(arg_\d+|func)$", re.I)
STOP = set("""a an the of to in for on and or is are be by with from as at it this that
these those if not no into its returns return param params args arg type rtype raises
self cls def none true false""".split())


def tokenize(text):
    out = []
    for ident in IDENT.findall(text):
        if ANON.match(ident):
            continue
        for p in PARTS.findall(ident):
            p = p.lower()
            if len(p) < 2 or p in STOP:
                continue
            if len(p) > 3 and p.endswith("s") and not p.endswith("ss"):
                p = p[:-1]  # crude plural stemming
            out.append(p)
    return out


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_pool(queries, cands):
    """BM25 score matrix of shape (len(queries), len(cands))."""
    docs = [tokenize(c["code"]) for c in cands]
    vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
    tf = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for t, n in Counter(d).items():
            tf[i, vocab[t]] = n
    dl = tf.sum(1, keepdims=True)
    df = (tf > 0).sum(0)
    idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
    w = idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / dl.mean()))

    out = np.zeros((len(queries), len(cands)), dtype=np.float32)
    for j, q in enumerate(queries):
        qc = Counter(t for t in tokenize(q["query"]) if t in vocab)
        if qc:
            cols = [vocab[t] for t in qc]
            out[j] = w[:, cols] @ np.fromiter(qc.values(), dtype=np.float32)
    return out


def top_k(scores, queries, cands, k=TOP_K):
    """Turn a (queries x cands) score matrix into {query_id: [candidate_id, ...]}."""
    ids = np.array([c["candidate_id"] for c in cands])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return {q["query_id"]: ids[o].tolist() for q, o in zip(queries, order)}


def rank_pool(queries, cands):
    return top_k(score_pool(queries, cands), queries, cands)


def rank_all(queries, cands):
    qs, cs = defaultdict(list), defaultdict(list)
    for q in queries:
        qs[q["pool"]].append(q)
    for c in cands:
        cs[c["pool"]].append(c)
    ranking = {}
    for pool in sorted(qs):
        ranking.update(rank_pool(qs[pool], cs[pool]))
    return ranking


def write_submission(ranking, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "candidate_id", "rank"])
        for qid, cids in ranking.items():
            for r, cid in enumerate(cids, 1):
                w.writerow([qid, cid, r])


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    queries = load_jsonl(f"{DATA}/{split}_queries.jsonl")
    cands = load_jsonl(f"{DATA}/{split}_candidates.jsonl")
    out = "submissions/dev_bm25.csv" if split == "dev" else "submissions/submission_test.csv"
    write_submission(rank_all(queries, cands), out)
    print("wrote", out)
    if split == "dev":
        from evaluate import score
        print(score(f"{DATA}/dev_answers.csv", out, f"{DATA}/dev_candidates.jsonl"))
