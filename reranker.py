"""Re-score uncertain query–code pairs with a local Qwen3 reranker."""

import numpy as np


SHORTLIST_SIZE = 5
MAX_QUERY_FRACTION = 0.20
MAX_LOG_GAP = 2.0
RERANK_WEIGHT = 0.40
GLOBAL_RERANK_WEIGHT = 0.80
MAX_TOKENS = 384
MAX_QUERY_TOKENS = 128
BATCH_SIZE = 16
INSTRUCTION = (
    "Given an English description of a Python function, retrieve the Python function "
    "that implements the described behavior."
)
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class CodeReranker:
    def __init__(self, model_dir, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, padding_side="left",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
            dtype=torch.float16 if device in ("mps", "cuda") else torch.float32,
        ).to(device).eval()
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.yes_token = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_token = self.tokenizer.convert_tokens_to_ids("no")

    def score_pairs(self, queries, codes):
        """Return logit(yes) minus logit(no) for each pair, in input order."""
        query_tokens = self.tokenizer(
            [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}" for query in queries],
            add_special_tokens=False, truncation=True, max_length=MAX_QUERY_TOKENS,
        ).input_ids
        code_tokens = self.tokenizer(
            [f"\n<Document>: {code}" for code in codes],
            add_special_tokens=False, truncation=True, max_length=MAX_TOKENS,
        ).input_ids
        inputs = []
        for query, code in zip(query_tokens, code_tokens, strict=True):
            room = MAX_TOKENS - len(self.prefix) - len(query) - len(self.suffix)
            inputs.append(self.prefix + query + code[:room] + self.suffix)

        scores = np.empty(len(inputs), dtype=np.float32)
        order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
        with self.torch.inference_mode():
            for start in range(0, len(order), BATCH_SIZE):
                indices = order[start:start + BATCH_SIZE]
                batch = self.tokenizer.pad(
                    {"input_ids": [inputs[index] for index in indices]},
                    padding=True, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]
                selected = logits[:, [self.yes_token, self.no_token]].float().cpu().numpy()
                scores[indices] = selected[:, 0] - selected[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("The reranker returned non-finite scores")
        return scores


def score_shortlist(reranker, order, scores, queries, codes):
    """Score the leading candidates of the least certain queries."""
    shortlist = order[:, :SHORTLIST_SIZE]
    if shortlist.shape[1] < 2:
        return None

    log_scores = np.log(np.take_along_axis(scores, shortlist, axis=1))
    gaps = log_scores[:, 0] - log_scores[:, 1]
    budget = max(1, int(len(gaps) * MAX_QUERY_FRACTION))
    uncertain = np.argsort(gaps, kind="stable")[:budget]
    uncertain = uncertain[gaps[uncertain] <= MAX_LOG_GAP]
    if uncertain.size == 0:
        return None

    print(f"Qwen3: scoring {len(uncertain)} queries against {shortlist.shape[1]} candidates each", flush=True)
    selected = shortlist[uncertain]
    cross_scores = reranker.score_pairs(
        [queries[row] for row in uncertain for _ in range(shortlist.shape[1])],
        [codes[index] for index in selected.flat],
    ).reshape(len(uncertain), shortlist.shape[1])
    return uncertain, selected, cross_scores


def rerank_shortlist(reranker, order, scores, queries, codes):
    """Reorder the shortlisted candidates separately for each query."""
    measured = score_shortlist(reranker, order, scores, queries, codes)
    if measured is None:
        return 0
    rows, candidates, cross_scores = measured
    combined = np.log(scores[rows[:, None], candidates]) + RERANK_WEIGHT * cross_scores
    reranked = np.argsort(-combined, axis=1, kind="stable")
    order[rows, :candidates.shape[1]] = np.take_along_axis(candidates, reranked, axis=1)
    return len(rows)


def rerank_pool_scores(reranker, order, scores, queries, codes):
    """Return full-pool log scores for a final round of balancing."""
    measured = score_shortlist(reranker, order, scores, queries, codes)
    if measured is None:
        return None, 0
    rows, candidates, cross_scores = measured
    cross_scores = cross_scores.astype(np.float64)
    # Treat a typical Qwen score within each shortlist as a neutral correction.
    centered = cross_scores - np.median(cross_scores, axis=1, keepdims=True)
    adjusted = np.log(scores)
    adjusted[rows[:, None], candidates] += GLOBAL_RERANK_WEIGHT * centered
    return adjusted, len(rows)
