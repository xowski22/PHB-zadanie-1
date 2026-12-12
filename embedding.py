"""Local CodeRankEmbed inference and a content-addressed embedding cache."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

QUERY_PREFIX = "Represent this query for searching relevant code: "
MAX_TOKENS = 384


class CodeEncoder:
    def __init__(self, model_path, cache_dir, device, batch_size):
        weights = model_path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing CodeRankEmbed weights at {weights}. See README.md.")
        if device == "auto":
            import torch

            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.device = device
        self.batch_size = batch_size
        self.model = None

    def encode(self, texts, label, query=False):
        if query:
            texts = [QUERY_PREFIX + text for text in texts]

        model_files = sorted(
            path for path in self.model_path.rglob("*")
            if path.is_file() and path.suffix in {".json", ".py", ".safetensors", ".txt"}
            and ".cache" not in path.relative_to(self.model_path).parts
        )
        signature = [
            (str(path.relative_to(self.model_path)), path.stat().st_size, path.stat().st_mtime_ns)
            for path in model_files
        ]
        key = hashlib.sha256(
            json.dumps([1, signature, MAX_TOKENS, self.device, texts]).encode()
        ).hexdigest()
        cache_file = self.cache_dir / f"{label}-{key[:24]}.npy"
        if cache_file.is_file():
            vectors = np.load(cache_file, allow_pickle=False)
            if vectors.shape == (len(texts), 768) and np.isfinite(vectors).all():
                print(f"{label}: loaded {len(texts)} cached embeddings", flush=True)
                return vectors

        if self.model is None:
            from sentence_transformers import SentenceTransformer

            print(
                f"CodeRankEmbed device={self.device}, batch={self.batch_size}, tokens={MAX_TOKENS}",
                flush=True,
            )
            self.model = SentenceTransformer(
                str(self.model_path.resolve()),
                device=self.device,
                trust_remote_code=True,
                local_files_only=True,
                model_kwargs={"use_safetensors": True},
            )
            self.model.max_seq_length = MAX_TOKENS
            self.model.eval()

        print(f"{label}: encoding {len(texts)} items", flush=True)
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True,
        ).astype(np.float32, copy=False)
        if not np.isfinite(vectors).all():
            raise ValueError(f"{label}: model returned non-finite embeddings")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache_dir, suffix=".npy", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            np.save(temporary, vectors, allow_pickle=False)
            os.replace(temporary, cache_file)
        finally:
            temporary.unlink(missing_ok=True)
        return vectors
