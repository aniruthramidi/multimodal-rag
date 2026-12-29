import sys
from pathlib import Path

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
