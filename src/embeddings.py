"""Embedding backends.

Preferred: sentence-transformers ``all-MiniLM-L6-v2`` (local, free).
Fallback: a pure-numpy TF-IDF embedder so the project runs fully offline
with no model download. The TF-IDF embedder is fitted on the corpus of the
index it serves; queries are transformed with the same vocabulary.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter

import numpy as np

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "is",
    "are", "was", "were", "what", "which", "does", "do", "show", "shows",
    "me", "all", "this", "that", "it", "its", "with", "from", "by", "at",
    "as", "be", "how", "describe", "explain", "summarise", "summarize",
}


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word/number tokens.

    Unicode-aware: letters, numbers and combining marks (categories
    L*/N*/M*) form tokens, so accented and non-Latin words survive
    whole ("café", "दिल्ली") instead of being mangled or dropped by an
    ASCII-only pattern, which left such documents with zero vectors.
    NFKC + casefold first, so full-width/ligature/decomposed spellings
    in a query match the composed form in the document. Decimal and
    thousands-separated numbers stay one token ("4.8", "150,000") so a
    numeric query matches the exact figure, not its digits.
    """
    normalised = unicodedata.normalize(
        "NFC", unicodedata.normalize("NFKC", text.casefold())
    )
    tokens: list[str] = []
    current: list[str] = []
    for i, ch in enumerate(normalised):
        category = unicodedata.category(ch)
        if category[0] in "LNM" or (ch in "\u200c\u200d" and current):
            current.append(ch)
        elif (
            ch in ".,"
            and current
            and current[-1].isdigit()
            and i + 1 < len(normalised)
            and normalised[i + 1].isdigit()
        ):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return [
        t.replace(",", "") for t in tokens if t not in STOPWORDS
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
