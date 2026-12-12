# CodeRankEmbed + BM25 + Sinkhorn

1. **Embed the input.** CodeRankEmbed runs locally and maps each query and function to a 768-number vector. The ranker compares those vectors using cosine similarity within each pool.
2. **Score word matches.** BM25 splits identifiers such as `download_urls` into words and skips anonymized names such as `Func` and `arg_0`.
3. **Combine both scores.** The ranker weights the two scores after scaling them.

   ```text
   score = 3.2 × (0.90 × 24 × cosine_similarity + 0.10 × 4 × log(1 + BM25))
   ```

4. **Rank within the pool.** The ranker exponentiates the scores, then runs 30 rounds of Sinkhorn normalization. Each round balances the scores across both queries and candidates. The ranker writes the 100 highest-scoring functions for each query.

The official scorer measured **0.8844 MRR@100**, **84.34% Recall@1**, and **95.74% Recall@10** on the 5,000 development queries. We chose the weights and score scale on that split.

We used the published checkpoint on Apple M4 with 16 GB of memory. Each input is capped at 384 tokens. The model authors report removing exact matches with downstream evaluation data, with similar examples still possible. [Run instructions](README.md) · [Model checkpoint](https://huggingface.co/nomic-ai/CodeRankEmbed/tree/3c4b60807d71f79b43f3c4363786d9493691f8b1) · [Training data](https://arxiv.org/html/2412.01007v2#S5)

## Selective reranking

With `--rerank`, Qwen3-Reranker-0.6B scores the five leading candidates for up to 20% of queries in each pool. The smallest gap between the top two log scores takes priority, and the gap must be at most 2. The reranker reads the query and function together and returns the difference between the `yes` and `no` logits. We add 0.40 times that difference to the log of the initial score and re-sort the five candidates.

On the 5,000 development queries, the second stage scored 5,000 pairs for 1,000 queries. It improved **MRR@100 from 0.8844 to 0.8999** and **Recall@1 from 84.34% to 86.80%**. The weight and selection threshold were chosen on `dev`. Selecting them on four pools and scoring the fifth gave a mean MRR@100 of 0.8998. [Reranker checkpoint](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)

## Reranking with a final Sinkhorn pass

With `--global-rerank`, Qwen3 scores the same pairs. For each selected query, the ranker subtracts the median Qwen3 score of its shortlist, multiplies the differences by 0.80, and adds them to the initial log scores of those candidates. It then runs 30 more rounds of Sinkhorn on the entire pool and sorts the candidates again.

On `dev` this reached **0.9041 MRR@100**, **87.16% Recall@1**, and **96.14% Recall@10**, using the same 5,000 Qwen3 scores. The weight was chosen on `dev`. Choosing the settings on four pools and scoring the fifth gave a mean MRR@100 of 0.9032.
