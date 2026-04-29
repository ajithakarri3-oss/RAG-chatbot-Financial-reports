"""Epic 6 tests: vector storage (Stories 6.1–6.5)."""
from __future__ import annotations

import uuid
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunks(n: int, company: str = "acme", year: int = 2024) -> list[dict]:
    """Return n simple chunk dicts for seeding the store."""
    return [
        {
            "chunk_id": f"{company}_{year}_{i}",
            "text": f"This is chunk number {i} for {company} {year}.",
            "metadata": {
                "company": company,
                "year": year,
                "report_type": "annual_report",
                "section": "financial_statements",
                "chunk_type": "prose",
                "page": i + 1,
                "chunk_index": i,
                "source_file": f"{company}_{year}.pdf",
            },
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Story 6.1 — Embedder produces 384-dim vectors
# ---------------------------------------------------------------------------

def test_embedder_single_sentence() -> None:
    from retrieval.vector_store import Embedder

    emb = Embedder()
    vec = emb.encode("hello world")
    assert len(vec) == 384, f"Expected 384 dims, got {len(vec)}"


def test_embedder_batch() -> None:
    from retrieval.vector_store import Embedder

    emb = Embedder()
    texts = ["first sentence", "second sentence", "third sentence"]
    vecs = emb.encode_batch(texts)
    assert len(vecs) == 3
    for v in vecs:
        assert len(v) == 384


def test_embedder_consistent() -> None:
    """Same text should produce the same vector."""
    from retrieval.vector_store import Embedder

    emb = Embedder()
    v1 = emb.encode("consistency check")
    v2 = emb.encode("consistency check")
    assert v1 == v2


# ---------------------------------------------------------------------------
# Story 6.2 — VectorStore add/query roundtrip
# ---------------------------------------------------------------------------

def test_add_and_query(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()

    chunks = _make_chunks(3, company="acme")
    texts = [c["text"] for c in chunks]
    embeddings = emb.encode_batch(texts)
    store.add_chunks(chunks, embeddings)

    results = store.query("chunk number 1", n_results=3)
    assert len(results) >= 1
    # At least one result should be from our seeded chunks
    returned_ids = [r["chunk_id"] for r in results]
    assert any(cid.startswith("acme_2024") for cid in returned_ids)


def test_query_returns_text_and_metadata(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()

    chunks = _make_chunks(2, company="zephyr")
    store.add_chunks(chunks, emb.encode_batch([c["text"] for c in chunks]))

    results = store.query("chunk number 0", n_results=2)
    assert len(results) >= 1
    first = results[0]
    assert "chunk_id" in first
    assert "text" in first
    assert "metadata" in first


# ---------------------------------------------------------------------------
# Story 6.3 — Metadata filtering narrows results
# ---------------------------------------------------------------------------

def test_where_filter_company(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()

    chunks_a = _make_chunks(3, company="alpha", year=2024)
    chunks_b = _make_chunks(3, company="beta", year=2024)
    all_chunks = chunks_a + chunks_b
    store.add_chunks(all_chunks, emb.encode_batch([c["text"] for c in all_chunks]))

    results = store.query("chunk", where={"company": "alpha"}, n_results=10)
    assert len(results) >= 1
    for r in results:
        assert r["metadata"]["company"] == "alpha", (
            f"Expected only alpha chunks, got {r['metadata']['company']}"
        )


def test_where_filter_year(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()

    chunks_2023 = _make_chunks(3, company="acme", year=2023)
    chunks_2024 = _make_chunks(3, company="acme", year=2024)
    all_chunks = chunks_2023 + chunks_2024
    store.add_chunks(all_chunks, emb.encode_batch([c["text"] for c in all_chunks]))

    results = store.query("chunk", where={"year": 2024}, n_results=10)
    assert len(results) >= 1
    for r in results:
        assert r["metadata"]["year"] == 2024


def test_count(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()
    chunks = _make_chunks(5)
    store.add_chunks(chunks, emb.encode_batch([c["text"] for c in chunks]))
    assert store.count() == 5


# ---------------------------------------------------------------------------
# Story 6.4 — Persistence across instances
# ---------------------------------------------------------------------------

def test_persistence(tmp_path: Path) -> None:
    from retrieval.vector_store import VectorStore, Embedder

    db_path = str(tmp_path / "chroma_persist")
    emb = Embedder()
    chunks = _make_chunks(4, company="persist_test")

    # First instance — add chunks
    store1 = VectorStore(path=db_path)
    store1.add_chunks(chunks, emb.encode_batch([c["text"] for c in chunks]))
    assert store1.count() == 4

    # Second instance pointing at same path — should see the same data
    store2 = VectorStore(path=db_path)
    assert store2.count() == 4


# ---------------------------------------------------------------------------
# Story 6.5 — Neighbor lookup by chunk_index range
# ---------------------------------------------------------------------------

def test_neighbor_query(tmp_path: Path) -> None:
    """Query chunks with chunk_index in [lo, hi] using $and filter."""
    from retrieval.vector_store import VectorStore, Embedder

    store = VectorStore(path=str(tmp_path / "chroma"))
    emb = Embedder()

    # 11 chunks, indexes 0..10, same section/company
    chunks = []
    for i in range(11):
        chunks.append({
            "chunk_id": f"acme_2024_{i}",
            "text": f"Financial analysis point number {i}.",
            "metadata": {
                "company": "acme",
                "year": 2024,
                "report_type": "annual_report",
                "section": "financial_statements",
                "chunk_type": "prose",
                "page": i + 1,
                "chunk_index": i,
                "source_file": "acme_2024.pdf",
            },
        })
    store.add_chunks(chunks, emb.encode_batch([c["text"] for c in chunks]))

    # Ask for chunks 4, 5, 6 by index range
    results = store.get_by_index_range(
        section="financial_statements",
        company="acme",
        year=2024,
        lo=4,
        hi=6,
    )
    assert len(results) == 3
    returned_indexes = sorted(r["metadata"]["chunk_index"] for r in results)
    assert returned_indexes == [4, 5, 6]
