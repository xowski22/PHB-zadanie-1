#!/usr/bin/env python3
"""Re-tune fusion and Qwen3 reranking for a given CodeRankEmbed checkpoint, with leave-one-pool-out CV.

The constants in rank.py / reranker.py were chosen for the base checkpoint. A fine-tuned model is more confident,
so its best settings may differ. Steps:
  A. fusion (SEMANTIC_WEIGHT, SCORE_SCALE), no reranker;
  B. Qwen3 scores the top 5 of EVERY dev query once (cached), then rerank settings are swept from that cache:
     mode (global = osior sink2, local = shortlist only), query fraction, gap threshold, weight;
  C. test predictions with the chosen settings.
A setting is chosen on all 5 dev pools; the leave-one-pool-out score (choose on 4 pools, score the 5th) is the
honest estimate. The defaults are kept unless the CV estimate beats them.

    python tune.py --model-dir .golem-cache/models/coderank-ft
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import rank
import reranker as rr
from embedding import CodeEncoder
from rank import bm25, group_indices, read_jsonl, sinkhorn, tokenize

ROOT = Path(__file__).resolve().parent
K = rr.SHORTLIST_SIZE


def load_split(args, split):
    queries = read_jsonl(args.data_dir / f"{split}_queries.jsonl")
    cands = read_jsonl(args.data_dir / f"{split}_candidates.jsonl")
    enc = CodeEncoder(args.model_dir, args.cache_dir, args.device, 32)
    qv = enc.encode([r["query"] for r in queries], f"{split}-queries", query=True)
    cv = enc.encode([r["code"] for r in cands], f"{split}-candidates")
    del enc
    qp, cp = group_indices(queries), group_indices(cands)
    pools = []
    for pool in sorted(qp):
        qi, ci = qp[pool], cp[pool]
        lex = 4 * np.log1p(bm25([tokenize(queries[i]["query"]) for i in qi],
                                [tokenize(cands[i]["code"], code=True) for i in ci]))
        pools.append(dict(qi=qi, ci=ci, lex=lex, cos=qv[qi] @ cv[ci].T,
                          qtext=[queries[i]["query"] for i in qi], ctext=[cands[i]["code"] for i in ci],
                          qid=[queries[i]["query_id"] for i in qi], cid=[cands[i]["candidate_id"] for i in ci]))
    return pools


def fused(p, w, scale):
    return sinkhorn(scale * ((1 - w) * p["lex"] + w * 24 * p["cos"]))


def gold_rank_from_scores(S, gold):
    return (S > S[np.arange(len(gold)), gold][:, None]).sum(1) + 1


def rr_from_ranks(r):
    return np.where(r <= 100, 1.0 / r, 0.0)


def apply_rerank(S, top, Q, cfg):
    """S: sinkhorn scores, top: (n, K) shortlist, Q: (n, K) Qwen scores. Returns final score matrix."""
    mode, frac, gap, w = cfg[:4]
    temp = cfg[4] if len(cfg) > 4 else 1.0
    if mode == "none":
        return S
    log_top = np.log(np.take_along_axis(S, top, axis=1))
    gaps = log_top[:, 0] - log_top[:, 1]
    budget = max(1, int(len(gaps) * frac))
    rows = np.argsort(gaps, kind="stable")[:budget]
    rows = rows[gaps[rows] <= gap]
    if rows.size == 0:
        return S
    if mode == "global":
        adj = np.log(S)
        centered = Q[rows] - np.median(Q[rows], axis=1, keepdims=True)
        adj[rows[:, None], top[rows]] += w * centered
        return sinkhorn(temp * adj)
    # local: re-sort the shortlist only; encode the new order as scores above everything else
    out = S.copy()
    comb = log_top[rows] + w * Q[rows]
    new = np.take_along_axis(top[rows], np.argsort(-comb, axis=1, kind="stable"), axis=1)
    big = S.max() + 1.0
    out[rows[:, None], new] = big + np.arange(K, 0, -1)[None, :]
    return out


def predict_pool(p, fusion, cfg, qwen, top_k=100):
    """Final ranking of one pool: fusion + Sinkhorn, then Qwen3 reranking with settings cfg (see apply_rerank).
    Qwen3 scores only the pairs the policy uses. Returns (queries, top_k) candidate indices."""
    S = fused(p, *fusion)
    top = np.argsort(-S, axis=1, kind="stable")[:, :K]
    Q = np.zeros(top.shape)
    if cfg[0] != "none":
        log_top = np.log(np.take_along_axis(S, top, axis=1))
        gaps = log_top[:, 0] - log_top[:, 1]
        rows = np.argsort(gaps, kind="stable")[:max(1, int(len(gaps) * cfg[1]))]
        rows = rows[gaps[rows] <= cfg[2]]
        if rows.size:
            Q[rows] = qwen.score_pairs([p["qtext"][r] for r in rows for _ in range(K)],
                                       [p["ctext"][j] for j in top[rows].flat]).reshape(-1, K)
    F = apply_rerank(S, top, Q, cfg)
    return np.argsort(-F, axis=1, kind="stable")[:, :top_k]


def lopo(per_cfg, cfgs, default):
    """per_cfg[cfg] = list of per-pool RR arrays. Returns (best on all, CV mean, default mean)."""
    n = len(next(iter(per_cfg.values())))
    mean = lambda c, ps: np.concatenate([per_cfg[c][i] for i in ps]).mean()
    allp = list(range(n))
    best = max(cfgs, key=lambda c: mean(c, allp))
    cv = [per_cfg[max(cfgs, key=lambda c: mean(c, [j for j in allp if j != k]))][k].mean() for k in allp]
    return best, mean(best, allp), float(np.mean(cv)), mean(default, allp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=ROOT / ".golem-cache/models/coderank-ft")
    ap.add_argument("--reranker-dir", type=Path, default=ROOT / ".golem-cache/models/qwen-reranker")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / ".golem-cache/embeddings")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", type=Path, default=ROOT / "submissions/submission_test_tuned.csv")
    ap.add_argument("--wide", action="store_true",
                    help="extended grid: global rerank weight up to 3 and final Sinkhorn temperature; the reference "
                         "is the earlier best (global, all queries, weight 1.3)")
    args = ap.parse_args()

    dev = load_split(args, "dev")
    import csv
    gold_of = {r["query_id"]: r["candidate_id"] for r in csv.DictReader(open(args.data_dir / "dev_answers.csv"))}
    golds = [np.array([p["cid"].index(gold_of[q]) for q in p["qid"]]) for p in dev]

    # A. fusion
    default_fusion = (rank.SEMANTIC_WEIGHT, rank.SCORE_SCALE)
    fcfgs = list(itertools.product((0.8, 0.85, 0.9, 0.95, 1.0), (2.4, 3.2, 4.0, 5.0)))
    fres = {c: [rr_from_ranks(gold_rank_from_scores(fused(p, *c), g)) for p, g in zip(dev, golds)] for c in fcfgs}
    fbest, fall, fcv, fdef = lopo(fres, fcfgs, default_fusion)
    print(f"A. fusion  default {default_fusion}: {fdef:.4f} | best {fbest}: {fall:.4f} | leave-one-pool-out {fcv:.4f}")
    fusion = fbest if fcv > fdef + 0.001 else default_fusion
    print(f"   using fusion {fusion}", flush=True)

    # B. Qwen3 on the top 5 of every dev query (once), then sweep rerank settings
    from reranker import CodeReranker
    device = "cuda" if args.device == "auto" else args.device
    qwen = CodeReranker(args.reranker_dir, device)
    S_dev, top_dev, Q_dev = [], [], []
    for p in dev:
        S = fused(p, *fusion)
        top = np.argsort(-S, axis=1, kind="stable")[:, :K]
        Q = qwen.score_pairs([t for t in p["qtext"] for _ in range(K)], [p["ctext"][j] for j in top.flat]).reshape(-1, K)
        S_dev.append(S); top_dev.append(top); Q_dev.append(Q.astype(np.float64))
        print(f"   Qwen3 scored pool ({len(p['qid'])} queries x {K})", flush=True)
    default_rr = ("global", rr.MAX_QUERY_FRACTION, rr.MAX_LOG_GAP, rr.GLOBAL_RERANK_WEIGHT)
    if args.wide:
        default_rr = ("global", 1.0, 1e9, 1.3, 1.0)
    rcfgs = [("none", 0, 0, 0)]
    rcfgs += [("global", f, g, w) for f in (0.2, 0.3, 0.5, 1.0) for g in (2.0, 3.0, 1e9) for w in (0.4, 0.6, 0.8, 1.0, 1.3)]
    rcfgs += [("local", f, g, w) for f in (0.2, 0.3, 0.5, 1.0) for g in (2.0, 3.0, 1e9) for w in (0.2, 0.4, 0.6, 0.8)]
    if args.wide:
        rcfgs = [default_rr] + [("global", f, 1e9, w, t) for f in (0.5, 1.0) for w in (1.0, 1.3, 1.6, 2.0, 2.5, 3.0)
                                for t in (0.7, 1.0, 1.5, 2.0)]
    rres = {}
    for c in rcfgs:
        rres[c] = []
        for S, top, Q, g in zip(S_dev, top_dev, Q_dev, golds):
            F = apply_rerank(S, top, Q, c)
            rres[c].append(rr_from_ranks(gold_rank_from_scores(F, g)))
    rbest, rall, rcv, rdef = lopo(rres, rcfgs, default_rr)
    print(f"B. rerank  default {default_rr}: {rdef:.4f} | best {rbest}: {rall:.4f} | leave-one-pool-out {rcv:.4f}")
    top5 = sorted(rcfgs, key=lambda c: -np.concatenate(rres[c]).mean())[:5]
    for c in top5:
        print(f"   {c}: {np.concatenate(rres[c]).mean():.4f}")
    chosen = rbest if rcv > rdef + (0.002 if args.wide else 0.001) else default_rr
    print(f"   using rerank {chosen}", flush=True)
    est = np.concatenate(rres[chosen]).mean()

    # C. test predictions with the chosen settings
    test = load_split(args, "test")
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("query_id", "candidate_id", "rank"))
        for p in test:
            order = predict_pool(p, fusion, chosen, qwen)
            for qid, o in zip(p["qid"], order):
                w.writerows((qid, p["cid"][j], r) for r, j in enumerate(o, 1))
    json.dump({"model": str(args.model_dir), "fusion": fusion, "rerank": chosen, "dev_mrr": est,
               "dev_lopo_rerank": rcv, "dev_default": rdef}, open(args.output.with_suffix(".json"), "w"), indent=1)
    print(f"C. wrote {args.output} (dev MRR@100 with these settings {est:.4f})", flush=True)


if __name__ == "__main__":
    main()
