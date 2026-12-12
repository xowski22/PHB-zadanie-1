#!/usr/bin/env python3
"""CPU-only safeguards experiment on fixed, previously inferred dev shortlists.

Run: .venv/bin/python experiments/02_guard.py
All parameter selection uses four pools and is evaluated on the fifth. No new
inference, shortlist changes, or production edits. Outputs default to /tmp.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import load_answers, load_submission, score
from rank import bm25, read_jsonl, tokenize


def metrics(ranks):
    return {"MRR@100": float(np.mean(np.where(ranks <= 100, 1 / ranks, 0))),
            "Recall@1": float(np.mean(ranks == 1)),
            "Recall@10": float(np.mean(ranks <= 10)), "queries": len(ranks)}


def configs():
    # Small interpretable families, including no guard and no rerank controls.
    result = []
    for weight in [0, .1, .2, .3, .4, .5, .6, .8]:
        result.append(("weight", weight, 0))
    for threshold in [.1, .25, .5, 1, 2, 3]:
        result.append(("margin", .4, threshold))
    for threshold in [0, 1, 2, 4, 8]:
        result.append(("bm25", .4, threshold))
    for threshold in [0, .1, .25, .5, 1]:
        result.append(("api", .4, threshold))
    for threshold in [128, 256, 512, 1024, 2048]:
        result.append(("length", .4, threshold))
    for threshold in [.5, 1, 2, 4]:
        result.append(("length_ratio", .4, threshold))
    return result


def api_terms(code):
    # Names of attribute accesses and function calls; excludes masked names.
    return {x.lower() for x in re.findall(r"\b([A-Za-z_]\w*)\s*(?=\(|\.)", code)
            if x != "Func" and not x.startswith("arg_")}


def predict(pool, config):
    family, weight, threshold = config
    combined = pool["log"] + weight * pool["cross"]
    permutation = np.argsort(-combined, axis=1, kind="stable")
    winner = permutation[:, 0]
    row = np.arange(len(winner))
    changed = winner != 0
    protect = np.zeros(len(winner), dtype=bool)
    if family == "margin":
        protect = combined[row, winner] - combined[:, 0] < threshold
    elif family in {"bm25", "api"}:
        evidence = pool[family]
        protect = evidence[:, 0] - evidence[row, winner] > threshold
    elif family == "length":
        protect = np.maximum(pool["length"][:, 0], pool["length"][row, winner]) > threshold
    elif family == "length_ratio":
        protect = pool["length"][row, winner] / np.maximum(pool["length"][:, 0], 1) > threshold
    # Revert the complete shortlist if guard fires; the untouched tail stays exact.
    permutation[protect & changed] = np.arange(5)
    ranks = pool["base_ranks"].copy()
    for position in range(5):
        rows = pool["gold_pos"] == permutation[:, position]
        ranks[pool["selected"][rows]] = position + 1
    return ranks, permutation, protect & changed


def load_pools(cache):
    answers = load_answers(ROOT / "data/dev_answers.csv")
    base = load_submission(ROOT / ".golem-cache/submission_dev.csv", answers)
    queries = {x["query_id"]: x for x in read_jsonl(ROOT / "data/dev_queries.jsonl")}
    codes = {x["candidate_id"]: x["code"] for x in read_jsonl(ROOT / "data/dev_candidates.jsonl")}
    pools = []
    for number in range(5):
        with np.load(cache / f"pool-{number}.npz") as z:
            p = {k: z[k] for k in z}
        p["base_ranks"] = np.array([base[q].get(answers[q][0], 101) for q in p["query_ids"]])
        p["gold_pos"] = np.array([next((i for i, c in enumerate(p["candidate_ids"][p["order"][r, :5]])
                                                         if c == answers[p["query_ids"][r]][0]), -1)
                                           for r in p["selected"]])
        p["log"] = p["shortlist_scores"][p["selected"]]
        texts = [codes[c] for c in p["candidate_ids"]]
        qt = [tokenize(queries[q]["query"]) for q in p["query_ids"][p["selected"]]]
        lex = bm25(qt, [tokenize(code, code=True) for code in texts])
        shortlist = p["order"][p["selected"], :5]
        p["bm25"] = np.take_along_axis(lex, shortlist, axis=1)
        p["length"] = np.array([[len(re.findall(r"\w+|[^\w\s]", texts[c])) for c in row] for row in shortlist])
        apis = [api_terms(code) for code in texts]
        p["api"] = np.array([[len(set(qt[r]) & apis[c]) / max(len(set(qt[r])), 1) for c in row]
                             for r, row in enumerate(shortlist)])
        p["texts"] = texts
        p["queries"] = queries
        # Verify cache contains the exact baseline order for every saved position.
        for r, q in enumerate(p["query_ids"]):
            assert all(base[q].get(p["candidate_ids"][c]) == i + 1 for i, c in enumerate(p["order"][r]))
        pools.append(p)
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/golem-z1-rerank-dev"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/golem-z1-experiment-02"))
    args = parser.parse_args()
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    pools = load_pools(args.cache)
    choices = configs()
    results = [[predict(p, c) for p in pools] for c in choices]
    raw_index = choices.index(("weight", .4, 0))
    raw = [x[0] for x in results[raw_index]]
    base = [p["base_ranks"] for p in pools]
    verified = Path("/tmp/golem-z1-rerank-dev-verified.csv")
    if verified.exists():
        answers = load_answers(ROOT / "data/dev_answers.csv")
        saved = load_submission(verified, answers)
        for number, p in enumerate(pools):
            _, permutation, _ = results[raw_index][number]
            order = p["order"].copy()
            order[p["selected"], :5] = np.take_along_axis(order[p["selected"], :5], permutation, axis=1)
            for q, row in zip(p["query_ids"], order):
                assert all(saved[q].get(p["candidate_ids"][c]) == i + 1 for i, c in enumerate(row))
    report = {"baseline": metrics(np.concatenate(base)), "raw_qwen": metrics(np.concatenate(raw)),
              "selected_queries": sum(len(p["selected"]) for p in pools),
              "inference_pairs_added": 0, "families": {}, "configs": []}
    for c, result in zip(choices, results):
        report["configs"].append({"config": c, **metrics(np.concatenate([x[0] for x in result]))})
    for family in ["weight", "margin", "bm25", "api", "length", "length_ratio", "all"]:
        # Every family may keep the existing .4 blend (first in tie order).
        eligible = [raw_index] + [i for i, c in enumerate(choices)
                                  if i != raw_index and (c[0] == family or family == "all")]
        folds, ranks, protected = [], [], []
        for held in range(5):
            # Stable, declared grid order breaks exact ties. Held-out labels never enter selection.
            best = max(eligible, key=lambda i: metrics(np.concatenate([results[i][j][0] for j in range(5) if j != held]))["MRR@100"])
            r, _, guard = results[best][held]
            folds.append({"held_pool": held, "config": choices[best], **metrics(r),
                          "raw_mrr": metrics(raw[held])["MRR@100"]})
            ranks.append(r)
            protected.append(guard)
        rb, rr, rg = np.concatenate(base), np.concatenate(raw), np.concatenate(ranks)
        demoted = (rb == 1) & (rr != 1)
        promoted = (rb != 1) & (rr == 1)
        report["families"][family] = {"folds": folds, **metrics(rg),
            "raw_demotions": int(demoted.sum()), "demotions_recovered": int((demoted & (rg == 1)).sum()),
            "raw_promotions": int(promoted.sum()), "promotions_lost": int((promoted & (rg != 1)).sum()),
            "all_query_rr_gains": int((rg < rr).sum()), "all_query_rr_losses": int((rg > rr).sum()),
            "guards_fired": sum(int(x.sum()) for x in protected)}
        if family == "all":
            chosen_ranks = ranks
    diagnostics = []
    for number, p in enumerate(pools):
        _, perm, _ = results[raw_index][number]
        for j, r in enumerate(p["selected"]):
            if perm[j, 0] == 0:
                continue
            w = perm[j, 0]
            br, qr = int(base[number][r]), int(raw[number][r])
            combined = p["log"][j] + .4 * p["cross"][j]
            diagnostics.append({"pool": number, "query_id": p["query_ids"][r],
                "query": p["queries"][p["query_ids"][r]]["query"],
                "base_rank": br, "qwen_rank": qr, "cv_guard_rank": int(chosen_ranks[number][r]),
                "demotion": br == 1 and qr != 1, "promotion": br != 1 and qr == 1,
                "winning_base_position": int(w + 1), "base_gap": p["gaps"][r],
                "override_margin": combined[w] - combined[0],
                "base_tokens_proxy": int(p["length"][j, 0]), "winner_tokens_proxy": int(p["length"][j, w]),
                "bm25_base_minus_winner": p["bm25"][j, 0] - p["bm25"][j, w],
                "api_base_minus_winner": p["api"][j, 0] - p["api"][j, w],
                "base_candidate": p["candidate_ids"][p["order"][r, 0]],
                "winner_candidate": p["candidate_ids"][p["order"][r, w]]})
    with (args.out / "changed_cases.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=diagnostics[0])
        writer.writeheader()
        writer.writerows(diagnostics)
    codes = {c: text for p in pools for c, text in zip(p["candidate_ids"], p["texts"])}
    (args.out / "demotion_cases.json").write_text(json.dumps([
        {**r, "correct_code": codes[r["base_candidate"]], "override_code": codes[r["winner_candidate"]]}
        for r in diagnostics if r["demotion"]], indent=2))
    report["diagnostic_groups"] = {}
    for group in ["demotion", "promotion", "other"]:
        rows = [r for r in diagnostics if (r[group] if group != "other" else not (r["demotion"] or r["promotion"]))]
        report["diagnostic_groups"][group] = {"count": len(rows), **{
            name: {"median": float(np.median([r[name] for r in rows])),
                   "q25": float(np.quantile([r[name] for r in rows], .25)),
                   "q75": float(np.quantile([r[name] for r in rows], .75))}
            for name in ["base_gap", "override_margin", "base_tokens_proxy", "winner_tokens_proxy", "bm25_base_minus_winner", "api_base_minus_winner"]}}
    # Produce a complete submission, then run official scorer including pool validation.
    outcsv = args.out / "guard_cv.csv"
    with outcsv.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "candidate_id", "rank"])
        for number, p in enumerate(pools):
            choice = tuple(report["families"]["all"]["folds"][number]["config"])
            _, perm, _ = predict(p, choice)
            order = p["order"].copy()
            order[p["selected"], :5] = np.take_along_axis(order[p["selected"], :5], perm, axis=1)
            for q, row in zip(p["query_ids"], order):
                writer.writerows((q, p["candidate_ids"][c], k + 1) for k, c in enumerate(row))
    report["official_cv"] = score(ROOT / "data/dev_answers.csv", outcsv, ROOT / "data/dev_candidates.jsonl")
    assert abs(report["official_cv"]["MRR@100"] - report["families"]["all"]["MRR@100"]) < 1e-12
    report["wall_seconds"] = time.perf_counter() - start
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in {"configs", "diagnostic_groups"}}, indent=2))


if __name__ == "__main__":
    main()
