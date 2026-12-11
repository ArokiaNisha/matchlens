"""Embedding providers. fastembed (ONNX, local, no API cost) is the real one; `hash` is an offline stand-in."""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from app.config import settings
from app.skills.taxonomy import extract_skills


class Embedder(Protocol):
    name: str
    key: str  # calibration key used by ranking configs
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


_TOKEN_RE = re.compile(r"[a-z0-9+#]+")


class HashEmbedder:
    """Hashing-trick bag of words + bigrams + canonical-skill features. Lexical, NOT truly semantic.

    Used for tests, CI and offline development so the whole pipeline runs without model downloads.
    """

    key = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        feats = [(t, 1.0) for t in tokens] + [(f"{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:])]
        feats += [(f"skill:{s}", 2.0) for s in extract_skills(text)]
        v = [0.0] * self.dim
        for f, wgt in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += wgt if (h >> 40) & 1 else -wgt
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    embed_queries = embed_documents


class FastEmbedEmbedder:
    key = "fastembed"

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)
        self.name = model_name
        self.dim = settings.embedding_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.passage_embed(texts)]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.query_embed(texts)]


@lru_cache
def get_embedder() -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder(settings.embedding_dim)
    return FastEmbedEmbedder(settings.embedding_model)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
