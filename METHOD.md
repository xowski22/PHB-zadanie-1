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
