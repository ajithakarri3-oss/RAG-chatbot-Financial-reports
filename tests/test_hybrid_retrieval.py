"""Tests for hybrid retrieval — RRF merging and cascade fallback."""
from __future__ import annotations


def test_rrf_chunk_in_both_lists_wins() -> None:
    from retrieval.retriever import _reciprocal_rank_fusion

    vec_hits = [
        {"chunk_id": "a", "text": "", "metadata": {}},
        {"chunk_id": "b", "text": "", "metadata": {}},
        {"chunk_id": "c", "text": "", "metadata": {}},
    ]
    bm25_hits = [
        {"chunk_id": "x", "text": "", "metadata": {}},
        {"chunk_id": "b", "text": "", "metadata": {}},   # b in both
        {"chunk_id": "y", "text": "", "metadata": {}},
    ]
    merged = _reciprocal_rank_fusion(vec_hits, bm25_hits, top_k=5)
    ids = [h["chunk_id"] for h in merged]
    # b appears in both → fused score is highest
    assert ids[0] == "b"


def test_rrf_singletons_both_appear() -> None:
    from retrieval.retriever import _reciprocal_rank_fusion

    vec_hits = [{"chunk_id": "v0", "text": "", "metadata": {}}]
    bm25_hits = [{"chunk_id": "k0", "text": "", "metadata": {}}]
    merged = _reciprocal_rank_fusion(vec_hits, bm25_hits, top_k=5)
    ids = {h["chunk_id"] for h in merged}
    assert ids == {"v0", "k0"}


def test_rrf_top_k_truncates() -> None:
    from retrieval.retriever import _reciprocal_rank_fusion

    vec_hits = [{"chunk_id": f"v{i}", "text": "", "metadata": {}} for i in range(10)]
    bm25_hits: list[dict] = []
    merged = _reciprocal_rank_fusion(vec_hits, bm25_hits, top_k=3)
    assert len(merged) == 3
