import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generator import citation, format_context, generate_answer
from src.vector_index import IndexedItem, SearchHit


def _hit(text, modality="text", page=1, score=0.5):
    return SearchHit(item=IndexedItem(text, modality, page), score=score)


def test_extractive_answer_dedupes_repeated_evidence(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    hits = [
        _hit("Revenue grew in Q4.", page=2, score=0.9),
        _hit("Revenue   grew in Q4.", page=2, score=0.8),
        _hit("Revenue grew in Q4.", page=3, score=0.7),
    ]
    answer = generate_answer("revenue?", hits)
    assert answer.count("[Text p.2]") == 1
    # Same text on a different page is different evidence: kept.
    assert answer.count("[Text p.3]") == 1


def test_format_context_dedupes_and_drops_blank_hits():
    context = format_context([
        _hit("Quarter: Q4; Revenue: 4.8", modality="table", page=1),
        _hit("Quarter: Q4; Revenue: 4.8", modality="table", page=1),
        _hit("   ", page=1),
    ])
    assert context.count("[Table p.1]") == 1


def test_blank_hits_only_reports_no_content(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    answer = generate_answer("anything?", [_hit("  ")])
    assert "No relevant content" in answer


def test_citation_handles_unknown_modality():
    assert citation(_hit("clip transcript", modality="audio", page=5)) == \
        "[Audio p.5]"
