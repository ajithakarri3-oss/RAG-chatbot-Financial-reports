"""Epic 10 tests: retrieval pipeline (Stories 10.1–10.3). Mandatory per PRD."""
from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_store(store, embedder, chunks: list[dict]) -> None:
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode_batch(texts)
    store.add_chunks(chunks, embeddings)


def _make_chunk(chunk_id: str, text: str, company: str, year: int,
                section: str, chunk_index: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "company": company,
            "year": year,
            "report_type": "annual_report",
            "section": section,
            "chunk_type": "prose",
            "page": chunk_index + 1,
            "chunk_index": chunk_index,
            "source_file": f"{company}_{year}.pdf",
        },
    }


def _sub_query(question: str, company: str | None = None,
               year: int | None = None, section: str | None = None):
    from retrieval.query_enhancer import SubQuery
    return SubQuery(
        question=question,
        target_company=company,
        target_year=year,
        target_section=section,
    )


# ---------------------------------------------------------------------------
# Story 10.1 — Metadata pre-filter narrows results
# ---------------------------------------------------------------------------

def test_metadata_prefilter_company(tmp_path: Path) -> None:
    """Only chunks matching target_company should be returned."""
    from retrieval.retriever import retrieve_for_subquery
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = (
        [_make_chunk(f"alpha_2024_{i}", f"Alpha financial result {i}.", "alpha", 2024,
                     "financial_statements", i) for i in range(5)]
        + [_make_chunk(f"beta_2024_{i}", f"Beta financial result {i}.", "beta", 2024,
                       "financial_statements", i) for i in range(5)]
    )
    _seed_store(store, embedder, chunks)

    sq = _sub_query("financial results", company="alpha", year=2024)
    results = retrieve_for_subquery(sq, store, embedder, top_k=10)

    assert len(results) >= 1
    for r in results:
        assert r["metadata"]["company"] == "alpha", (
            f"Expected only alpha chunks, got {r['metadata']['company']}"
        )


def test_metadata_prefilter_year(tmp_path: Path) -> None:
    from retrieval.retriever import retrieve_for_subquery
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = (
        [_make_chunk(f"acme_2023_{i}", f"Acme 2023 result {i}.", "acme", 2023,
                     "financial_statements", i) for i in range(4)]
        + [_make_chunk(f"acme_2024_{i}", f"Acme 2024 result {i}.", "acme", 2024,
                       "financial_statements", i) for i in range(4)]
    )
    _seed_store(store, embedder, chunks)

    sq = _sub_query("Acme results", company="acme", year=2024)
    results = retrieve_for_subquery(sq, store, embedder, top_k=10)

    assert len(results) >= 1
    for r in results:
        assert r["metadata"]["year"] == 2024


def test_no_filter_returns_results(tmp_path: Path) -> None:
    """SubQuery with no company/year should still return results."""
    from retrieval.retriever import retrieve_for_subquery
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = [_make_chunk(f"acme_2024_{i}", f"Revenue analysis {i}.", "acme", 2024,
                          "financial_statements", i) for i in range(3)]
    _seed_store(store, embedder, chunks)

    sq = _sub_query("revenue analysis")
    results = retrieve_for_subquery(sq, store, embedder, top_k=3)
    assert len(results) >= 1


# ---------------------------------------------------------------------------
# Story 10.2 — Neighbor expansion ±1
# ---------------------------------------------------------------------------

def test_neighbor_expansion(tmp_path: Path) -> None:
    """A hit on chunk_index=5 should pull in chunks 4 and 6."""
    from retrieval.retriever import retrieve_for_subquery
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    # 10 chunks, index 0..9, same section
    chunks = [
        _make_chunk(f"acme_2024_{i}",
                    "Revenue analysis detail." if i == 5 else f"Other content line {i}.",
                    "acme", 2024, "financial_statements", i)
        for i in range(10)
    ]
    _seed_store(store, embedder, chunks)

    sq = _sub_query("Revenue analysis detail", company="acme", year=2024)
    results = retrieve_for_subquery(sq, store, embedder, top_k=1)

    returned_indexes = [r["metadata"]["chunk_index"] for r in results]
    # Should include the hit (5) plus at least one neighbor (4 or 6)
    assert 5 in returned_indexes, "Hit chunk must be present"
    assert 4 in returned_indexes or 6 in returned_indexes, (
        f"Expected neighbor 4 or 6, got indexes {returned_indexes}"
    )


def test_neighbor_expansion_boundary(tmp_path: Path) -> None:
    """Neighbor expansion at index 0 should not request index -1."""
    from retrieval.retriever import retrieve_for_subquery
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = [
        _make_chunk(f"acme_2024_{i}",
                    "First chunk special content." if i == 0 else f"Content line {i}.",
                    "acme", 2024, "financial_statements", i)
        for i in range(5)
    ]
    _seed_store(store, embedder, chunks)

    sq = _sub_query("First chunk special content", company="acme", year=2024)
    results = retrieve_for_subquery(sq, store, embedder, top_k=1)

    returned_indexes = [r["metadata"]["chunk_index"] for r in results]
    assert 0 in returned_indexes
    assert -1 not in returned_indexes  # no negative index should appear


# ---------------------------------------------------------------------------
# Story 10.3 — Multi-subquery deduplication
# ---------------------------------------------------------------------------

def test_dedupe_across_subqueries(tmp_path: Path) -> None:
    """Same chunk retrieved by two sub-queries must appear only once."""
    from retrieval.retriever import retrieve
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = [_make_chunk(f"acme_2024_{i}", f"Financial detail number {i}.",
                          "acme", 2024, "financial_statements", i) for i in range(5)]
    _seed_store(store, embedder, chunks)

    sq1 = _sub_query("Financial detail", company="acme", year=2024)
    sq2 = _sub_query("Financial detail", company="acme", year=2024)

    results = retrieve([sq1, sq2], store, embedder, top_k=5)

    chunk_ids = [r["chunk_id"] for r in results]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_ids found after deduplication"


def test_retrieve_merges_subqueries(tmp_path: Path) -> None:
    """retrieve() over two subqueries for different companies returns chunks from both."""
    from retrieval.retriever import retrieve
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    embedder = Embedder()

    chunks = (
        [_make_chunk(f"alpha_2024_{i}", f"Alpha revenue {i}.", "alpha", 2024,
                     "financial_statements", i) for i in range(3)]
        + [_make_chunk(f"beta_2024_{i}", f"Beta revenue {i}.", "beta", 2024,
                       "financial_statements", i) for i in range(3)]
    )
    _seed_store(store, embedder, chunks)

    sq1 = _sub_query("Alpha revenue", company="alpha", year=2024)
    sq2 = _sub_query("Beta revenue", company="beta", year=2024)

    results = retrieve([sq1, sq2], store, embedder, top_k=3)

    companies_returned = {r["metadata"]["company"] for r in results}
    assert "alpha" in companies_returned
    assert "beta" in companies_returned
