#!/usr/bin/env python3
"""Fine-tune CodeRankEmbed on the anonymised training pairs (contrastive, in-batch negatives).

    python finetune.py --output .golem-cache/models/coderank-ft
    python rank.py --split dev --model-dir .golem-cache/models/coderank-ft      # compare with 0.8844

Training code is anonymised like dev/test first (anonymize.py: `Func`, `arg_N`), otherwise the model would learn
to match words to function and variable names that test code does not have.
"""
import argparse
import gzip
import json
import random
import shutil
from pathlib import Path

import torch

from anonymize import anonymize
from embedding import QUERY_PREFIX

ROOT = Path(__file__).resolve().parent


def load_pairs(path, n, seed, offset=0):
    rows = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    # the organisers' filters for dev/test: queries of 3+ words, code up to 4000 characters
    rows = [r for r in rows if len(r["query"].split()) >= 3 and len(r["code"]) <= 4000]
    seen, unique = set(), []
    for r in rows:  # a repeated docstring in one batch would be a false negative
        if r["query"] not in seen:
            seen.add(r["query"])
            unique.append(r)
    random.Random(seed).shuffle(unique)
    unique = unique[offset:]  # same shuffle, so --offset 100000 continues with pairs not seen yet
    return unique[:n] if n else unique


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, default=ROOT / ".golem-cache/models/coderank")
    p.add_argument("--train", type=Path, default=ROOT / "data/train.jsonl.gz",
                   help="raw train file; it is anonymised on the fly unless --already-anonymised")
    p.add_argument("--already-anonymised", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / ".golem-cache/models/coderank-ft")
    p.add_argument("--n-train", type=int, default=0, help="number of pairs, 0 = all (~245k)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=256, help="pairs per step = in-batch negatives")
    p.add_argument("--mini-batch", type=int, default=64, help="texts per GPU pass; lower it on OOM")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offset", type=int, default=0, help="skip the first N shuffled pairs (already used)")
    p.add_argument("--save-steps", type=int, default=200)
    args = p.parse_args()

    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    rows = load_pairs(args.train, args.n_train, args.seed, args.offset)
    codes = [r["code"] if args.already_anonymised else anonymize(r["code"]) for r in rows]
    train = Dataset.from_dict({"anchor": [QUERY_PREFIX + r["query"] for r in rows], "positive": codes})
    print(f"{len(train)} training pairs", flush=True)

    cuda = torch.cuda.is_available()
    model = SentenceTransformer(str(args.model_dir.resolve()), device="cuda" if cuda else "cpu", trust_remote_code=True,
                                local_files_only=True, model_kwargs={"use_safetensors": True})
    model.max_seq_length = args.max_tokens
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch)
    bf16 = cuda and torch.cuda.is_bf16_supported()
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(args.output) + "-checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup,
        lr_scheduler_type="cosine",
        bf16=bf16, fp16=cuda and not bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=20,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
        dataloader_num_workers=2,
        seed=args.seed,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train, loss=loss)
    # resume automatically if a previous Slurm job was cut off by its time limit
    ckpts = sorted(Path(targs.output_dir).glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)

    model.save(str(args.output))
    # the model's own code (Nomic BERT) must sit next to the weights, or it will not load with local_files_only
    for f in args.model_dir.glob("*.py"):
        if not (args.output / f.name).exists():
            shutil.copy(f, args.output / f.name)
    json.dump(vars(args) | {"model_dir": str(args.model_dir), "train": str(args.train), "output": str(args.output),
                            "n_pairs": len(train)},
              open(args.output / "finetune_args.json", "w"), indent=1)
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
