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

## Fine-tuning CodeRankEmbed on the training pairs

The published checkpoint was trained on other data, and dev/test code is anonymised. We continued training it on
`data/train.jsonl.gz` (`finetune.py`, run on the faculty Slurm cluster with `slurm/finetune.sbatch`).

**Anonymising train first.** Training code keeps real function and variable names that test code does not have.
`anonymize.py` rewrites train the way dev/test were rewritten. We inferred the rules from `dev_candidates.jsonl`:
parameters, assignment targets and `for` targets become `arg_0, arg_1, …` in order of first appearance; `with … as`,
`except … as`, lambda parameters and attributes keep their names; the function's own name is replaced by `Func` as
a plain substring everywhere (also `plt.show` → `plt.Func`, inside other identifiers and inside strings). We checked
the result against dev statistics on 5,000 training functions:

| Statistic | dev | train after `anonymize.py` |
|---|---|---|
| starts with `def Func(arg_0` | 94.6% | 94.3% |
| contains `.Func(` | 6.7% | 6.3% |
| `Func` appears more than once | 20.5% | 21.0% |
| `for <real name> in` | 6.4% | 9.6% |

The first version replaced the function name only as a whole token; the "more than once" row (10.6% vs 20.5%)
exposed that, and the substring rule fixed it.

**Training.** Contrastive loss with in-batch negatives (`CachedMultipleNegativesRankingLoss`), 256 pairs per batch
(255 negatives per query), no duplicate docstrings in a batch, lr 1e-5 with 5% warm-up and cosine decay, one epoch,
256 tokens per input during training (384 at prediction, as before). The organisers' filters were applied to train
too (queries of 3+ words, code up to 4,000 characters). Two runs on one GPU of the cluster's `gpu-m` partition (RTX PRO 6000 Blackwell), about 33 minutes each:

1. `coderank-ft`: the published checkpoint, pairs 1-100,000 of the shuffled training set (seed 0).
2. `coderank-ft2`: continues from `coderank-ft` on pairs 100,001-200,000, which it had not seen.

## Re-tuning the reranking for the fine-tuned model

The fusion and reranking constants above were chosen for the published checkpoint. `tune.py` re-checks them for a
given checkpoint: it sweeps the fusion weight and score scale, has Qwen3 score the top 5 of every dev query once,
then sweeps the rerank mode (shortlist only or global Sinkhorn), the share of queries, the gap threshold and the
weight. Every choice is validated leave-one-pool-out (chosen on four pools, scored on the fifth), and a default is
replaced only if that estimate beats it. For `coderank-ft2` the fusion stayed as it was (best 0.9316 vs 0.9313, CV
0.9309). The reranking changed to global rerank of **all** queries, no gap threshold, weight 1.3: 0.9438 on dev,
**0.9438 leave-one-pool-out**, against 0.9401 with the defaults. Its implementation reproduces `rank.py`: with the
default settings it gives the same 0.9313 as `rank.py` without the reranker.

## Results

| Pipeline | dev MRR@100 | dev Recall@1 | dev Recall@10 | test MRR@100 |
|---|---|---|---|---|
| CodeRankEmbed + BM25 + Sinkhorn | 0.8844 | 0.843 | 0.957 | |
| + Qwen3 shortlist rerank | 0.8999 | 0.868 | | |
| + global rerank (sink2) | 0.9041 | 0.872 | 0.961 | |
| `coderank-ft`, no reranker | 0.9277 | 0.898 | 0.975 | |
| `coderank-ft` + shortlist rerank | 0.9325 | 0.906 | 0.975 | 0.9160 (submission #77) |
| `coderank-ft` + global rerank | 0.9378 | 0.912 | 0.977 | |
| `coderank-ft2`, no reranker | 0.9313 | 0.902 | 0.977 | |
| `coderank-ft2` + shortlist rerank | 0.9365 | 0.911 | 0.977 | |
| **`coderank-ft2` + tuned global rerank** | **0.9438** | | | **0.9304** (submission #141; Recall@1 0.899, Recall@10 0.9786) |

Test scores come from the organisers' server; #141 is our final submission, 0.013 below its dev score. On #77 the
test score was 0.016 below dev: Recall@10 matched
(0.9748 vs 0.9754) and Recall@1 dropped (0.878 vs 0.906), so the loss is in ordering the very top. Test comes from
262 repositories against 703 for dev, which likely puts more similar functions into one pool; the constants tuned
on dev may also fit test slightly worse. We did not use test submissions to choose settings.

**Leakage checks.** None of the 5,000 dev or test queries occurs in train, and after anonymisation 1 dev function
and 0 test functions are identical to a training function. No dev or test data was used for training.

## Reproducing

```sh
bash slurm/setup.sh                                   # venv, pinned checkpoints, data/train_anon.jsonl.gz
sbatch slurm/finetune.sbatch                          # -> .golem-cache/models/coderank-ft
sbatch --export=ALL,BASE=.golem-cache/models/coderank-ft,OFFSET=100000,OUT=.golem-cache/models/coderank-ft2 \
  slurm/finetune.sbatch                               # -> .golem-cache/models/coderank-ft2
sbatch --export=ALL,MODEL=.golem-cache/models/coderank-ft2 slurm/tune.sbatch
# -> submissions/submission_test_coderank-ft2_tuned.csv
```

The fine-tuned checkpoint is not published; the commands above (or `submission.ipynb` with
`RUN_FINETUNE = True`) rebuild it from the pinned public checkpoint and `data/train.jsonl.gz` in about 70
minutes on one GPU. `submission.ipynb` runs the whole final pipeline, from checkpoints to the test file.

## Working with an AI agent: reflection

We used Claude Code (in PyCharm) as a pair programmer for the second half of the work: it wrote the fine-tuning,
anonymisation, tuning and Slurm scripts on top of the retrieval pipeline above, and ran the experiments. What we kept under our own control, and why:

- **Every jump was checked before we trusted it.** Fine-tuning moved dev from 0.88 to 0.93, the kind of jump the
  organisers warn is usually a bug. Before using it we checked train/dev/test overlap (above) and that no dev data
  reached training.
- **Settings were chosen leave-one-pool-out, not on test feedback.** After the dev/test gap on #77 we did not tune
  against submissions; `tune.py` only replaces a default if the held-out estimate beats it.
- **The anonymiser was validated against data, not trusted.** The agent's first version looked right on examples;
  comparing statistics with dev showed it missed the substring replacement of the function name.
- **Third-party code was reviewed before it ran.** The agent's sandbox blocked loading CodeRankEmbed with
  `trust_remote_code` until we approved it explicitly. We pinned the revision and read its Python files first (no
  network or process calls, weights in safetensors), and prediction loads only local files.
- **The agent made mistakes we had to catch:** batch settings that ran out of GPU memory on Colab, a wait loop that
  never ended (its `pgrep` matched itself), a job sent to a partition without our reservation and with a time limit
  past its end, a claim that two jobs would run in parallel when the hackathon QOS allows one GPU per user, and an
  evaluation file name that a later job overwrote. None of these reached a submission because each result was
  checked with `evaluate.py` / `validate_submission.py`.
- **Humans made the outward-facing decisions:** which file to submit, when to submit, pushing code and publishing
  the model. The agent never ran `submit.sh`.
