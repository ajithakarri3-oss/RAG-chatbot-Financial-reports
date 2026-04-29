"""Tests for BM25Index — tokenization, scoring, metadata filter, build."""
from __future__ import annotations


def _make_chunk(chunk_id: str, text: str, **meta) -> dict:
    return {"chunk_id": chunk_id, "text": text, "metadata": meta}


def test_tokenizer_keeps_digits_and_currency() -> None:
    from retrieval.bm25_index import _tokenize

    toks = _tokenize("Total revenues were INR 81.5 billion in Q3FY26")
    assert "inr" in toks
    assert "81.5" in toks
    assert "billion" in toks
    assert "q3fy26" in toks
    assert "i" not in toks  # one-char tokens dropped


def test_query_finds_chunk_with_rare_anchors() -> None:
    from retrieval.bm25_index import BM25Index

    chunks = [
        _make_chunk("c0", "We had a strong revenue quarter overall."),
        _make_chunk("c1", "Revenue mix continues to favor data services."),
        _make_chunk("c2", "Total revenues increased to INR 81.5 billion in Q3."),
        _make_chunk("c3", "Q&A: thank you for joining the call today."),
    ]
    bm25 = BM25Index()
    bm25.build(chunks)

    hits = bm25.query("revenue INR 81.5 billion", n_results=2)
    assert hits, "expected at least one hit"
    assert hits[0]["chunk_id"] == "c2", f"expected c2 to win, got {[h['chunk_id'] for h in hits]}"


def test_metadata_filter_eq_and_and() -> None:
    from retrieval.bm25_index import BM25Index

    chunks = [
        _make_chunk("a1", "alpha revenue", company="acme", year=2024),
        _make_chunk("z1", "zephyr revenue", company="zephyr", year=2024),
        _make_chunk("a2", "alpha old revenue", company="acme", year=2023),
    ]
    bm25 = BM25Index()
    bm25.build(chunks)

    where = {"$and": [{"company": {"$eq": "acme"}}, {"year": {"$eq": 2024}}]}
    hits = bm25.query("revenue", where=where, n_results=10)
    assert {h["chunk_id"] for h in hits} == {"a1"}


def test_remove_all_clears_index() -> None:
    from retrieval.bm25_index import BM25Index

    bm25 = BM25Index()
    bm25.build([_make_chunk("c0", "alpha beta", company="x")])
    assert bm25.count() == 1

    bm25.remove_all()
    assert bm25.count() == 0
    assert bm25.query("alpha", n_results=5) == []


def test_empty_index_returns_no_hits() -> None:
    from retrieval.bm25_index import BM25Index

    bm25 = BM25Index()
    assert bm25.query("anything", n_results=5) == []
