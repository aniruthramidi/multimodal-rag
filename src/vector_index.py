"""One vector index per modality.

Uses FAISS (IndexFlatIP on L2-normalised vectors = cosine similarity) when
faiss-cpu is installed, otherwise a numpy cosine-similarity fallback with
the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .embeddings import get_embedder


@dataclass
class IndexedItem:
    text: str
    modality: str  # "text" | "image" | "table"
    page: int
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchHit:
    item: IndexedItem
    score: float


class VectorIndex:
    def __init__(self, modality: str, embedder=None) -> None:
        self.modality = modality
        self.embedder = embedder if embedder is not None else get_embedder()
        self.items: list[IndexedItem] = []
        self._vectors: np.ndarray | None = None
        self._faiss_index = None
        self.backend = "empty"

    def __len__(self) -> int:
        return len(self.items)

    def build(self, items: list[IndexedItem]) -> "VectorIndex":
        self.items = list(items)
        if not self.items:
            self.backend = "empty"
            return self
        texts = [it.text for it in self.items]
        self.embedder.fit(texts)
        self._vectors = self.embedder.encode(texts).astype(np.float32)
        try:
            import faiss

            self._faiss_index = faiss.IndexFlatIP(self._vectors.shape[1])
            self._faiss_index.add(self._vectors)
            self.backend = "faiss"
        except Exception:
            self._faiss_index = None
            self.backend = "numpy-cosine"
        return self

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if not self.items or self._vectors is None:
            return []
        q = self.embedder.encode([query]).astype(np.float32)
        k = min(top_k, len(self.items))
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q, k)
            pairs = zip(idxs[0].tolist(), scores[0].tolist())
        else:
            sims = (self._vectors @ q[0]).tolist()
            order = np.argsort(sims)[::-1][:k].tolist()
            pairs = [(i, sims[i]) for i in order]
        return [
            SearchHit(item=self.items[i], score=float(s))
            for i, s in pairs
            if i >= 0
        ]
