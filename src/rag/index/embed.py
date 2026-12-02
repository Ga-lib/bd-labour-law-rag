"""Embedding models behind one small interface.

FastEmbedEmbedder - real model (bge-small-en-v1.5, 384-dim, ONNX on CPU, no PyTorch).
HashingEmbedder   - deterministic bag-of-words hashing; no download. Used in tests and
                    offline dev only. It is NOT a semantic model.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Protocol

from rag.index.bm25 import tokenize


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: Path | None = None):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir or ""))
        self.dim = self.model.embedding_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # passage_embed / query_embed apply the model's own prefixes (bge uses an
        # instruction prefix on queries only), which matters for retrieval quality.
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
