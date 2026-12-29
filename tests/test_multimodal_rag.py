"""Unit + end-to-end tests. Run: python -m pytest tests/ -q
All tests run offline (no OPENAI_API_KEY): TF-IDF embeddings, FAISS or
numpy index, extractive cited answers."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.pop("OPENAI_API_KEY", None)

from src.embeddings import TfidfEmbedder  # noqa: E402
from src.generator import generate_answer  # noqa: E402
from src.multimodal_parser import ExtractedTable, chunk_text, parse_pdf  # noqa: E402
from src.pipeline import MultimodalRAG  # noqa: E402
from src.query_router import Route, route_query  # noqa: E402
from src.table_processor import deterministic_description  # noqa: E402
from src.vector_index import IndexedItem, VectorIndex  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "data/sample_docs/annual_report.pdf"


# --- router ---------------------------------------------------------------
@pytest.mark.parametrize(
    "query,expected",
    [
        ("Explain the authentication flow", Route.TEXT),
        ("What does the flowchart in section 3 show?", Route.IMAGE),
        ("Describe the architecture diagram", Route.IMAGE),
        ("What was Q4 revenue?", Route.TABLE),
        ("What were the year-over-year growth percentages?", Route.TABLE),
        ("Summarise all key findings", Route.ALL),
        ("What does the chart say about revenue growth?", Route.ALL),
    ],
)
def test_router(query, expected):
    assert route_query(query) is expected


# --- chunking / embeddings --------------------------------------------------
def test_chunk_text_splits_long_text():
    chunks = chunk_text("word " * 500, max_chars=200, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_tfidf_embedder_ranks_matching_doc_first():
    emb = TfidfEmbedder().fit(["parcel tracking delivery", "revenue growth quarter"])
    vecs = emb.encode(["parcel tracking delivery", "revenue growth quarter"])
    q = emb.encode(["tracking parcel"])[0]
    assert float(vecs[0] @ q) > float(vecs[1] @ q)


# --- table description ------------------------------------------------------
def test_deterministic_table_description_keeps_values():
    table = ExtractedTable(
        rows=[["Quarter", "Revenue"], ["Q4", "4.8"]], page=2
    )
    desc = deterministic_description(table)
    assert "Quarter: Q4" in desc and "Revenue: 4.8" in desc
    assert "page 2" in desc


# --- index + retriever merge -------------------------------------------------
def test_vector_index_search():
    index = VectorIndex("text", embedder=TfidfEmbedder()).build(
        [
            IndexedItem("authentication otp login token", "text", 1),
            IndexedItem("quarterly revenue growth", "text", 2),
        ]
    )
    hits = index.search("otp login", top_k=1)
    assert hits and hits[0].item.page == 1


def test_generator_cites_modality_and_page():
    index = VectorIndex("table", embedder=TfidfEmbedder()).build(
        [IndexedItem("Quarter: Q4; Revenue: 4.8", "table", 3)]
    )
    answer = generate_answer("Q4 revenue?", index.search("Q4 revenue"))
    assert "[Table p.3]" in answer and "4.8" in answer


# --- parser + end to end on the sample PDF -----------------------------------
@pytest.fixture(scope="module")
def rag(tmp_path_factory):
    assert SAMPLE.exists(), "run scripts/make_sample_pdf.py first"
    engine = MultimodalRAG()
    engine.index_pdf(SAMPLE)
    return engine


def test_parser_extracts_all_modalities(rag):
    doc = rag.document
    assert doc.text_blocks, "no text extracted"
    assert len(doc.tables) == 1
    assert doc.tables[0].rows[-1][0] == "Q4"
    assert len(doc.images) == 1
    assert Path(doc.images[0].path).exists()
    assert "Architecture" in doc.images[0].surrounding_text


def test_text_question(rag):
    ans = rag.ask("Explain the authentication flow")
    assert ans.route is Route.TEXT
    assert "one-time password" in ans.text
    assert "[Text p.1]" in ans.text


def test_table_question(rag):
    ans = rag.ask("What was Q4 revenue?")
    assert ans.route is Route.TABLE
    assert "4.8" in ans.text
    assert "[Table p.1]" in ans.text


def test_image_question(rag):
    ans = rag.ask("What does the architecture diagram show?")
    assert ans.route is Route.IMAGE
    assert "[Image p.1]" in ans.text
    assert "API gateway" in ans.text


def test_summary_question_uses_all_modalities(rag):
    ans = rag.ask("Summarise all key findings")
    assert ans.route is Route.ALL
    modalities = {h.item.modality for h in ans.hits}
    assert modalities == {"text", "image", "table"}


def test_skip_flags():
    engine = MultimodalRAG(skip_images=True, skip_tables=True)
    doc = engine.index_pdf(SAMPLE)
    assert doc.images == [] and doc.tables == []
    ans = engine.ask("Explain the authentication flow")
    assert "one-time password" in ans.text
