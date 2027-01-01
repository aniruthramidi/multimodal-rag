import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import TfidfEmbedder
from src.vector_index import IndexedItem, VectorIndex


def test_index_save_load_roundtrip(tmp_path):
    index = VectorIndex("table", embedder=TfidfEmbedder()).build([
        IndexedItem("Quarter Q4 revenue 4.8", "table", 1,
                    metadata={"csv_path": "q.csv"}),
        IndexedItem("authentication otp login", "table", 2),
    ])
    index.save(tmp_path / "idx")
    loaded = VectorIndex.load(tmp_path / "idx")
    assert loaded.modality == "table"
    assert len(loaded) == 2
    hits = loaded.search("Q4 revenue", top_k=1)
    assert hits[0].item.page == 1
    assert hits[0].item.metadata["csv_path"] == "q.csv"


def test_empty_index_roundtrip(tmp_path):
    VectorIndex("image", embedder=TfidfEmbedder()).save(tmp_path / "empty")
    loaded = VectorIndex.load(tmp_path / "empty")
    assert len(loaded) == 0
    assert loaded.search("anything") == []


def test_search_rejects_non_positive_top_k():
    index = VectorIndex("text", embedder=TfidfEmbedder()).build(
        [IndexedItem("revenue growth", "text", 1)]
    )
    with pytest.raises(ValueError, match="top_k"):
        index.search("revenue", top_k=0)


def test_empty_rebuild_clears_previous_vectors(tmp_path):
    index = VectorIndex("text", embedder=TfidfEmbedder()).build(
        [IndexedItem("revenue growth", "text", 1)]
    )
    index.build([])
    assert len(index) == 0
    assert index.search("revenue") == []
    index.save(tmp_path / "idx")
    assert np.load(tmp_path / "idx" / "vectors.npy").shape == (0, 0)
    assert len(VectorIndex.load(tmp_path / "idx")) == 0


def test_load_rejects_item_vector_count_mismatch(tmp_path):
    index = VectorIndex("text", embedder=TfidfEmbedder()).build([
        IndexedItem("revenue growth", "text", 1),
        IndexedItem("otp login", "text", 2),
    ])
    index.save(tmp_path / "idx")
    # Simulate a truncated / mismatched vectors file.
    np.save(tmp_path / "idx" / "vectors.npy",
            np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="Corrupt index"):
        VectorIndex.load(tmp_path / "idx")


def test_load_rejects_vector_dimension_mismatch(tmp_path):
    index = VectorIndex("text", embedder=TfidfEmbedder()).build(
        [IndexedItem("revenue growth", "text", 1)]
    )
    index.save(tmp_path / "idx")
    # Same row count, wrong embedding dimension vs the saved TF-IDF vocab.
    np.save(tmp_path / "idx" / "vectors.npy",
            np.zeros((1, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="Corrupt index"):
        VectorIndex.load(tmp_path / "idx")


def test_load_rejects_non_contiguous_vocab_indices(tmp_path):
    index = VectorIndex("text", embedder=TfidfEmbedder()).build(
        [IndexedItem("revenue growth", "text", 1)]
    )
    index.save(tmp_path / "idx")
    meta_path = tmp_path / "idx" / "index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["embedder"]["vocab"] = {"revenue": 0, "growth": 7}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt index"):
        VectorIndex.load(tmp_path / "idx")
