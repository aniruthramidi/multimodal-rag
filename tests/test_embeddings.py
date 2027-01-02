import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import TfidfEmbedder, tokenize


def test_tokenize_keeps_decimal_numbers_whole():
    assert tokenize("Revenue was 4.8 million in Q4") == [
        "revenue", "4.8", "million", "q4",
    ]


def test_tokenize_normalises_thousands_separators():
    assert tokenize("150,000 users") == ["150000", "users"]
    assert tokenize("150000 users") == ["150000", "users"]


def test_tokenize_still_splits_on_sentence_punctuation():
    assert tokenize("API gateway. Redis cache, PostgreSQL") == [
        "api", "gateway", "redis", "cache", "postgresql",
    ]


def test_decimal_query_matches_exact_figure():
    emb = TfidfEmbedder().fit(
        ["revenue 4.8 million", "revenue 48 million", "revenue 4 million"]
    )
    vecs = emb.encode(
        ["revenue 4.8 million", "revenue 48 million", "revenue 4 million"]
    )
    q = emb.encode(["4.8"])[0]
    scores = [float(v @ q) for v in vecs]
    assert scores[0] > scores[1] and scores[0] > scores[2]


def test_tokenize_keeps_non_ascii_words_whole():
    # An ASCII-only pattern turned "café" into "caf", "résumé" into
    # "r"/"sum" and dropped Devanagari entirely (zero-vector documents).
    assert tokenize("Café résumé naïve") == ["café", "résumé", "naïve"]
    assert tokenize("दिल्ली मुंबई") == ["दिल्ली", "मुंबई"]


def test_tokenize_normalises_spelling_variants():
    # Full-width, ligature and decomposed-accent spellings in a query
    # must match the plain composed form stored in the document.
    assert tokenize("Ｃａｆｅ\u0301 ﬁle ４.８") == ["café", "file", "4.8"]


def test_non_ascii_query_matches_document():
    emb = TfidfEmbedder().fit(["दिल्ली यात्रा गाइड", "revenue growth quarter"])
    vecs = emb.encode(["दिल्ली यात्रा गाइड", "revenue growth quarter"])
    q = emb.encode(["दिल्ली"])[0]
    assert float(vecs[0] @ q) > float(vecs[1] @ q)
