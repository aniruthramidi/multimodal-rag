"""One vector index per modality.

Uses FAISS (IndexFlatIP on L2-normalised vectors = cosine similarity) when
faiss-cpu is installed, otherwise a numpy cosine-similarity fallback with
the same interface.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .embeddings import TfidfEmbedder, get_embedder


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
    def __init__(self, modality: str, embedder: object | None = None) -> None:
        self.modality = modality
        self.embedder = embedder if embedder is not None else get_embedder()
        self.items: list[IndexedItem] = []
        self._vectors: np.ndarray | None = None
        self._faiss_index = None
        self.backend = "empty"

    def __len__(self) -> int:
        return len(self.items)

    def build(self, items: list[IndexedItem]) -> VectorIndex:
        self.items = list(items)
        if not self.items:
            # Clear any previous build so stale vectors are never searched
            # or persisted alongside an empty item list.
            self._vectors = None
            self._faiss_index = None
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
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.items or self._vectors is None:
            return []
        q = self.embedder.encode([query]).astype(np.float32)
        k = min(top_k, len(self.items))
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q, k)
            pairs = zip(idxs[0].tolist(), scores[0].tolist(), strict=True)
        else:
            sims = (self._vectors @ q[0]).tolist()
            order = np.argsort(sims)[::-1][:k].tolist()
            pairs = [(i, sims[i]) for i in order]
        return [
            SearchHit(item=self.items[i], score=float(s))
            for i, s in pairs
            if i >= 0
        ]

    def save(self, directory: str | Path) -> Path:
        """Persist items, vectors and TF-IDF state so indexing is reusable."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        vectors = (
            self._vectors
            if self._vectors is not None
            else np.zeros((0, 0), dtype=np.float32)
        )
        np.save(path / "vectors.npy", vectors)
        embedder_state: dict = {"name": self.embedder.name}
        if isinstance(self.embedder, TfidfEmbedder):
            embedder_state["vocab"] = self.embedder.vocab
            embedder_state["idf"] = (
                self.embedder.idf.tolist() if self.embedder.idf is not None else []
            )
        (path / "index.json").write_text(
            json.dumps(
                {
                    "modality": self.modality,
                    "items": [asdict(item) for item in self.items],
                    "embedder": embedder_state,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, directory: str | Path) -> VectorIndex:
        path = Path(directory)
        data = json.loads((path / "index.json").read_text(encoding="utf-8"))
        state = data.get("embedder", {})
        if state.get("name") == TfidfEmbedder.name:
            embedder = TfidfEmbedder()
            embedder.vocab = {str(k): int(v) for k, v in state["vocab"].items()}
            embedder.idf = np.asarray(state["idf"], dtype=np.float32)
        else:
            embedder = get_embedder()
        index = cls(data["modality"], embedder=embedder)
        index.items = [IndexedItem(**item) for item in data["items"]]
        vectors = np.load(path / "vectors.npy")
        if vectors.ndim != 2 or vectors.shape[0] != len(index.items):
            raise ValueError(
                f"Corrupt index in {path}: {len(index.items)} items but "
                f"vectors have shape {vectors.shape}"
            )
        if isinstance(embedder, TfidfEmbedder) and embedder.idf is not None:
            if len(embedder.vocab) != len(embedder.idf):
                raise ValueError(
                    f"Corrupt index in {path}: TF-IDF vocab has "
                    f"{len(embedder.vocab)} terms but idf has "
                    f"{len(embedder.idf)} weights"
                )
            if sorted(embedder.vocab.values()) != list(range(len(embedder.vocab))):
                # Duplicate / out-of-range column indices would otherwise
                # surface later as an IndexError inside encode().
                raise ValueError(
                    f"Corrupt index in {path}: TF-IDF vocab indices are "
                    f"not a permutation of 0..{len(embedder.vocab) - 1}"
                )
            if len(index.items) and vectors.shape[1] != len(embedder.vocab):
                # Query vectors are vocab-sized; a mismatched saved matrix
                # would crash inside FAISS/numpy at search time instead.
                raise ValueError(
                    f"Corrupt index in {path}: vectors have dimension "
                    f"{vectors.shape[1]} but TF-IDF vocab has "
                    f"{len(embedder.vocab)} terms"
                )
        if len(index.items) and vectors.size:
            index._vectors = vectors.astype(np.float32)
            try:
                import faiss

                index._faiss_index = faiss.IndexFlatIP(index._vectors.shape[1])
                index._faiss_index.add(index._vectors)
                index.backend = "faiss"
            except Exception:
                index.backend = "numpy-cosine"
        return index
