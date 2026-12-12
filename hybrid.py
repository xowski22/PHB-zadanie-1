"""Hybrid ranker: BM25 + dense embeddings, fused per query, optionally calibrated with Sinkhorn.

Usage:
    python hybrid.py dev  coderank[,gte-mb]            # grid search (w, T) on dev + leave-one-pool-out CV,
                                                       # writes submissions/dev_hybrid.csv with the best setting
    python hybrid.py dev  coderank 0                   # same, only on pool 0 (quick check)
    python hybrid.py test coderank 0.95 3              # writes submissions/submission_test.csv with w=0.95, T=3
Embeddings must already be cached by embed.py (cache/{model}_{split}.npz).

Scoring, inside each pool of 1000 queries x 1000 candidates:
  1. every score matrix (BM25, cosine per model) is z-normalised per query over the 1000 candidates;
  2. fused = (1 - w) * z_bm25 + w * mean(z_emb);
  3. if T > 0: Sinkhorn. P = exp(T * fused), then rows and columns are normalised in turn (30 rounds).
     Each pool pairs every query with exactly one candidate, so a candidate that scores high for many
     queries is pushed down for the queries it fits less well. T = 0 turns this off.
"""
import csv
import itertools
import sys
from collections import defaultdict

import numpy as np

from bm25_baseline import DATA, load_jsonl, score_pool, top_k, write_submission

SINKHORN_ROUNDS = 30
W_GRID = np.round(np.arange(0.5, 1.001, 0.05), 2)
T_GRID = (0, 2, 3, 4, 6)


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def sinkhorn(s, rounds=SINKHORN_ROUNDS):
    p = np.exp(s - s.max(1, keepdims=True))
    for _ in range(rounds):
        p /= p.sum(1, keepdims=True)
        p /= p.sum(0, keepdims=True)
    return p


def final_scores(zb, ze, w, t):
    fused = (1 - w) * zb + w * ze
    return sinkhorn(t * fused) if t > 0 else fused


def pool_scores(split, models, pool_filter=None):
    """Return [(queries, cands, z_bm25, z_emb)] for every pool."""
    queries = load_jsonl(f"{DATA}/{split}_queries.jsonl")
    cands = load_jsonl(f"{DATA}/{split}_candidates.jsonl")
    suffix = "" if pool_filter is None else "_p" + "-".join(map(str, sorted(pool_filter)))
    embs = []
    for m in models:
        z = np.load(f"cache/{m}_{split}{suffix}.npz")
        embs.append(({q: i for i, q in enumerate(z["qid"])}, z["q"], {c: i for i, c in enumerate(z["cid"])}, z["c"]))
    qs, cs = defaultdict(list), defaultdict(list)
    for q in queries:
        qs[q["pool"]].append(q)
    for c in cands:
        cs[c["pool"]].append(c)
    out = []
    for pool in sorted(qs):
        if pool_filter is not None and pool not in pool_filter:
            continue
        pq, pc = qs[pool], cs[pool]
        zb = zscore(score_pool(pq, pc))
        ze = [zscore(qe[[qi[q["query_id"]] for q in pq]] @ ce[[ci[c["candidate_id"]] for c in pc]].T)
              for qi, qe, ci, ce in embs]
        out.append((pq, pc, zb, np.mean(ze, 0)))
    return out


def reciprocal_ranks(part, gold, w, t):
    pq, pc, zb, ze = part
    s = final_scores(zb, ze, w, t)
    col = {c["candidate_id"]: i for i, c in enumerate(pc)}
    g = np.array([col[gold[q["query_id"]]] for q in pq])
    rank = (s > s[np.arange(len(pq)), g][:, None]).sum(1) + 1
    return np.where(rank <= 100, 1.0 / rank, 0.0)


def main():
    split, models = sys.argv[1], sys.argv[2].split(",")
    if split == "dev":
        pool_filter = {int(p) for p in sys.argv[3].split(",")} if len(sys.argv) > 3 else None
        parts = pool_scores("dev", models, pool_filter)
        with open(f"{DATA}/dev_answers.csv") as f:
            gold = {r["query_id"]: r["candidate_id"] for r in csv.DictReader(f)}
        grid = list(itertools.product(W_GRID, T_GRID))
        # rr[setting][pool] = array of reciprocal ranks
        rr = {g: [reciprocal_ranks(p, gold, *g) for p in parts] for g in grid}
        mean = lambda g, pools: np.concatenate([rr[g][i] for i in pools]).mean()
        allp = range(len(parts))
        print("MRR@100 on dev (rows: w = weight of embeddings, cols: T = Sinkhorn temperature, 0 = off)")
        print("  w   " + "".join(f"T={t:<6}" for t in T_GRID))
        for w in W_GRID:
            print(f"{w:.2f}  " + "".join(f"{mean((w, t), allp):.4f}  " for t in T_GRID))
        best = max(grid, key=lambda g: mean(g, allp))
        print(f"best on dev: w={best[0]}, T={best[1]}, MRR@100={mean(best, allp):.4f}")
        if len(parts) > 1:  # leave-one-pool-out: pick (w, T) on 4 pools, score on the 5th
            cv = []
            for k in allp:
                train = [i for i in allp if i != k]
                g = max(grid, key=lambda g: mean(g, train))
                cv.append(rr[g][k].mean())
            print(f"leave-one-pool-out MRR@100: {np.mean(cv):.4f}  (per pool {np.round(cv, 4).tolist()})")
            ranking = {}
            for pq, pc, zb, ze in parts:
                ranking.update(top_k(final_scores(zb, ze, *best), pq, pc))
            write_submission(ranking, "submissions/dev_hybrid.csv")
            print("wrote submissions/dev_hybrid.csv")
    else:
        w, t = float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        ranking = {}
        for pq, pc, zb, ze in pool_scores("test", models):
            ranking.update(top_k(final_scores(zb, ze, w, t), pq, pc))
        write_submission(ranking, "submissions/submission_test.csv")
        print(f"wrote submissions/submission_test.csv (models={models}, w={w}, T={t})")


if __name__ == "__main__":
    main()
