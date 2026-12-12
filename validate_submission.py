#!/usr/bin/env python3
"""Validate test submission structure and candidate-pool membership; does not score."""
import csv, json, sys
from collections import defaultdict

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: python validate_submission.py SUBMISSION.csv test_queries.jsonl test_candidates.jsonl")
    sub, qpath, cpath = sys.argv[1:]
    queries = {x["query_id"]: x["pool"] for x in load_jsonl(qpath)}
    candidates = {x["candidate_id"]: x["pool"] for x in load_jsonl(cpath)}
    ranks, seen = defaultdict(set), defaultdict(set)
    with open(sub, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["query_id", "candidate_id", "rank"]:
            raise SystemExit(f"INVALID: header must be query_id,candidate_id,rank; got {reader.fieldnames}")
        rows = 0
        for line, row in enumerate(reader, 2):
            q, c = row["query_id"], row["candidate_id"]
            if q not in queries: raise SystemExit(f"INVALID: line {line}: unknown query_id {q!r}")
            if c not in candidates: raise SystemExit(f"INVALID: line {line}: unknown candidate_id {c!r}")
            try: r = int(row["rank"])
            except Exception: raise SystemExit(f"INVALID: line {line}: rank must be integer")
            if not 1 <= r <= 100: raise SystemExit(f"INVALID: line {line}: rank must be 1..100")
            if r in ranks[q]: raise SystemExit(f"INVALID: line {line}: duplicate rank {r} for {q}")
            if c in seen[q]: raise SystemExit(f"INVALID: line {line}: duplicate candidate {c} for {q}")
            if candidates[c] != queries[q]: raise SystemExit(f"INVALID: line {line}: candidate {c} belongs to another pool")
            ranks[q].add(r); seen[q].add(c); rows += 1
    missing = sorted(set(queries) - set(ranks))
    if missing: raise SystemExit(f"INVALID: {len(missing)} queries have no ranked candidates; first: {missing[:5]}")
    print(f"VALID: {rows} rows; {len(ranks)} of {len(queries)} queries covered; all candidate pools and ranks are valid.")

if __name__ == "__main__": main()
