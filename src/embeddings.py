"""Embedding backends.

Preferred: sentence-transformers ``all-MiniLM-L6-v2`` (local, free).
Fallback: a pure-numpy TF-IDF embedder so the project runs fully offline
with no model download. The TF-IDF embedder is fitted on the corpus of the
index it serves; queries are transformed with the same vocabulary.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Keep decimal / thousands-separated numbers as one token ("4.8",
# "150,000") so a numeric query matches the exact figure, not its digits.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "is",
    "are", "was", "were", "what", "which", "does", "do", "show", "shows",
    "me", "all", "this", "that", "it", "its", "with", "from", "by", "at",
    "as", "be", "how", "describe", "explain", "summarise", "summarize",
}


def tokenize(text: str) -> list[str]:
    return [
        t.replace(",", "")
        for t in _TOKEN.findall(text.lower())
        if t not in STOPWORDS
    ]


class TfidfEmbedder:
    """Minimal TF-IDF embedder (numpy only)."""

    name = "tfidf-fallback"

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        docs = [tokenize(t) for t in texts]
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        terms = sorted(df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = max(len(docs), 1)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms],
            dtype=np.float32,
        )
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.idf is None:
            self.fit(texts)
        assert self.idf is not None
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(tokenize(text))
            for term, count in counts.items():
                idx = self.vocab.get(term)
                if idx is not None:
                    out[row, idx] = (1.0 + math.log(count)) * self.idf[idx]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class MiniLMEmbedder:
    """sentence-transformers all-MiniLM-L6-v2, if installed."""

    name = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def fit(self, texts: list[str]) -> MiniLMEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(prefer_minilm: bool = True):
    """Return MiniLM embedder when available, else TF-IDF fallback."""
    if prefer_minilm:
        try:
            return MiniLMEmbedder()
        except Exception:
            pass
    return TfidfEmbedder()
