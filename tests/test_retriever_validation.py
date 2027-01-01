import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import TfidfEmbedder
from src.multi_retriever import MultiRetriever
from src.query_router import Route
from src.vector_index import IndexedItem, VectorIndex


def _index(modality, text=None):
    index = VectorIndex(modality, embedder=TfidfEmbedder())
    if text is not None:
        index.build([IndexedItem(text, modality, 1)])
    return index


def _retriever():
    return MultiRetriever(
        _index("text", "revenue grew in Q4"),
        _index("image"),
        _index("table"),
    )


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_retrieve_rejects_blank_query(query):
    with pytest.raises(ValueError, match="blank"):
        _retriever().retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_retrieve_rejects_non_positive_top_k_even_when_empty(top_k):
    empty = MultiRetriever(_index("text"), _index("image"), _index("table"))
    with pytest.raises(ValueError, match="top_k"):
        empty.retrieve("revenue", top_k=top_k)
    with pytest.raises(ValueError, match="top_k"):
        _retriever().retrieve("revenue", top_k=top_k)


def test_retrieve_still_returns_hits_for_valid_query():
    route, hits = _retriever().retrieve("grew", top_k=1)
    assert route is Route.TEXT
    assert hits and hits[0].item.modality == "text"
