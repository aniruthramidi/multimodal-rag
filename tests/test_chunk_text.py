import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multimodal_parser import chunk_text


@pytest.mark.parametrize(
    "max_chars,overlap", [(0, 0), (-5, 0), (100, 100), (100, 101), (100, -1)]
)
def test_chunk_text_rejects_bad_sizes(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=max_chars, overlap=overlap)


def test_long_paragraph_splits_on_word_boundaries():
    words = [f"word{i}" for i in range(120)]
    chunks = chunk_text(" ".join(words), max_chars=100, overlap=25)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # No word is cut in half at a chunk boundary.
    assert {w for c in chunks for w in c.split()} == set(words)


def test_long_paragraph_chunks_overlap():
    words = [f"word{i}" for i in range(120)]
    chunks = chunk_text(" ".join(words), max_chars=100, overlap=25)
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert set(first.split()) & set(second.split())


def test_single_overlong_word_is_hard_split():
    chunks = chunk_text("x" * 250, max_chars=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks).count("x") >= 250


def test_blank_text_chunks_to_nothing():
    assert chunk_text("  \n\n  ") == []
