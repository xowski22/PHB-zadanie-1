#!/usr/bin/env python3
"""Rank Python functions by description, within the supplied candidate pools."""

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from embedding import CodeEncoder
from evaluate import score
from reranker import CodeReranker, rerank_pool_scores, rerank_shortlist


MASKED = re.compile(r"\b(?:Func|arg_\d+)\b")
ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
CAMEL_CASE = re.compile(r"([a-z0-9])([A-Z])")
WORD = re.compile(r"[a-z]+|\d+")
SEMANTIC_WEIGHT = 0.90
SCORE_SCALE = 3.2
SINKHORN_ROUNDS = 30
TOP_K = 100
ROOT = Path(__file__).resolve().parent


def tokenize(text, *, code=False):
    if code:
        text = MASKED.sub(" ", text)
    text = ACRONYM.sub(r"\1 \2", text)
    text = CAMEL_CASE.sub(r"\1 \2", text)
    return WORD.findall(text.lower())


def bm25(query_tokens, code_tokens):
    counts = [Counter(tokens) for tokens in code_tokens]
    lengths = np.array([len(tokens) for tokens in code_tokens])
    length_factor = 1.2 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1))

    postings = defaultdict(list)
    for candidate, count in enumerate(counts):
        for token, frequency in count.items():
            postings[token].append((candidate, frequency))

    weights = {}
    for token, posting in postings.items():
        candidates, frequencies = np.asarray(posting).T
        idf = np.log1p((len(counts) - len(candidates) + 0.5) / (len(candidates) + 0.5))
        weights[token] = (
            candidates, idf * 2.2 * frequencies / (frequencies + length_factor[candidates]),
        )

    scores = np.zeros((len(query_tokens), len(code_tokens)))
    for query, tokens in enumerate(query_tokens):
        for token in sorted(set(tokens)):
            if token in weights:
                indices, values = weights[token]
                scores[query, indices] += values
    return scores


def sinkhorn(scores):
    weights = np.exp(scores - scores.max(axis=1, keepdims=True), dtype=np.float64)
    for _ in range(SINKHORN_ROUNDS):
        weights /= weights.sum(axis=1, keepdims=True)
        weights /= weights.sum(axis=0, keepdims=True)
    return weights


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def group_indices(records):
    pools = defaultdict(list)
    for index, record in enumerate(records):
        pools[record["pool"]].append(index)
    return pools


def write_rankings(args):
    queries = read_jsonl(args.data_dir / f"{args.split}_queries.jsonl")
    candidates = read_jsonl(args.data_dir / f"{args.split}_candidates.jsonl")
    query_pools = group_indices(queries)
    candidate_pools = group_indices(candidates)
    if query_pools.keys() != candidate_pools.keys():
        raise ValueError("Query and candidate files have different pools")

    encoder = CodeEncoder(args.model_dir, args.cache_dir, args.device, args.batch_size)
    query_vectors = encoder.encode(
        [row["query"] for row in queries], f"{args.split}-queries", query=True,
    )
    code_vectors = encoder.encode(
        [row["code"] for row in candidates], f"{args.split}-candidates",
    )
    device = encoder.device
    del encoder
    reranker = CodeReranker(args.reranker_dir, device) if args.rerank else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=args.output.parent, delete=False,
    )
    temporary = Path(temporary_file.name)
    try:
        with temporary_file as file:
            writer = csv.writer(file)
            writer.writerow(("query_id", "candidate_id", "rank"))
            for pool, query_indices in sorted(query_pools.items()):
                candidate_indices = candidate_pools[pool]
                query_texts = [queries[i]["query"] for i in query_indices]
                code_texts = [candidates[i]["code"] for i in candidate_indices]
                query_tokens = [tokenize(text) for text in query_texts]
                code_tokens = [tokenize(text, code=True) for text in code_texts]
                lexical_scores = 4 * np.log1p(bm25(query_tokens, code_tokens))
                cosine_scores = query_vectors[query_indices] @ code_vectors[candidate_indices].T
                combined_scores = (
                    (1 - SEMANTIC_WEIGHT) * lexical_scores
                    + SEMANTIC_WEIGHT * 24 * cosine_scores
                )
                scores = sinkhorn(SCORE_SCALE * combined_scores)
                order = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K]

                if args.global_rerank:
                    adjusted, count = rerank_pool_scores(reranker, order, scores, query_texts, code_texts)
                    if adjusted is not None:
                        order = np.argsort(-sinkhorn(adjusted), axis=1, kind="stable")[:, :TOP_K]
                    print(f"pool {pool}: rebalanced after reranking {count} of {len(query_indices)} queries", flush=True)
                elif reranker is not None:
                    count = rerank_shortlist(reranker, order, scores, query_texts, code_texts)
                    print(f"pool {pool}: reranked {count} of {len(query_indices)} queries", flush=True)

                candidate_ids = [candidates[i]["candidate_id"] for i in candidate_indices]
                for query_index, indices in zip(query_indices, order):
                    query_id = queries[query_index]["query_id"]
                    writer.writerows(
                        (query_id, candidate_ids[index], rank)
                        for rank, index in enumerate(indices, start=1)
                    )
                print(f"pool {pool}: ranked {len(query_indices)} queries", flush=True)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".golem-cache/models/coderank")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".golem-cache/embeddings")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rerank", action="store_true", help="re-score uncertain matches with local Qwen3")
    parser.add_argument("--global-rerank", action="store_true", help="run Qwen3 and rebalance each pool with Sinkhorn")
    parser.add_argument("--reranker-dir", type=Path, default=ROOT / ".golem-cache/models/qwen-reranker")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.rerank = args.rerank or args.global_rerank
    if args.rerank and not (args.reranker_dir / "model.safetensors").is_file():
        parser.error(f"Missing Qwen3 reranker at {args.reranker_dir}. See README.md.")
    if args.output is None:
        suffix = "_global_rerank" if args.global_rerank else "_reranked" if args.rerank else ""
        args.output = ROOT / "submissions" / f"submission_{args.split}{suffix}.csv"
    try:
        write_rankings(args)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {args.output}", flush=True)
    if args.split == "dev":
        result = score(
            args.data_dir / "dev_answers.csv", args.output, args.data_dir / "dev_candidates.jsonl",
        )
        print("  ".join(
            f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in result.items()
        ))


if __name__ == "__main__":
    main()
