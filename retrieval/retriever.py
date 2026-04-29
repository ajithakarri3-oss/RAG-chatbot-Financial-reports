"""Retrieval pipeline: filter → vector + BM25 search → RRF fusion → neighbor expansion → dedupe."""
from __future__ import annotations

from typing import TYPE_CHECKING

from config.settings import NEIGHBOR_WINDOW, TOP_K

if TYPE_CHECKING:
    from retrieval.bm25_index import BM25Index
    from retrieval.query_enhancer import SubQuery
    from retrieval.vector_store import Embedder, VectorStore


# Reciprocal Rank Fusion constant (Cormack 2009 default).
_RRF_K = 60


def retrieve_for_subquery(
    sub_query: "SubQuery",
    store: "VectorStore",
    embedder: "Embedder",
    bm25: "BM25Index | None" = None,
    top_k: int = TOP_K,
) -> list[dict]:
    """Run one sub-query: cascade-relax filter → vector + BM25 → RRF → neighbor expand."""
    relax_steps = [
        ("strict", {}),
        ("dropped_section", {"drop_section": True}),
        ("dropped_section_year", {"drop_section": True, "drop_year": True}),
        ("no_filter", {"drop_section": True, "drop_year": True, "drop_company": True}),
    ]

    hits: list[dict] = []
    used_step = "strict"
    last_breakdown: dict[str, list[str]] = {"vec": [], "bm25": [], "merged": []}

    for step_name, kwargs in relax_steps:
        where = _build_where(sub_query, **kwargs)

        vec_hits = store.query(
            sub_query.question,
            embedder=embedder,
            where=where,
            n_results=top_k,
        )

        bm25_hits: list[dict] = []
        if bm25 is not None and bm25.count() > 0:
            bm25_hits = bm25.query(
                sub_query.question,
                where=where,
                n_results=top_k,
            )

        merged = _reciprocal_rank_fusion(vec_hits, bm25_hits, top_k=top_k)

        used_step = step_name
        last_breakdown = {
            "vec": [h["chunk_id"] for h in vec_hits],
            "bm25": [h["chunk_id"] for h in bm25_hits],
            "merged": [h["chunk_id"] for h in merged],
        }
        if merged:
            hits = merged
            break

    # Trace info attached to the sub_query for the UI.
    setattr(sub_query, "_relax_step", used_step)
    setattr(sub_query, "_hybrid_breakdown", last_breakdown)

    # Expand each hit by ±NEIGHBOR_WINDOW within the same section/company/year
    expanded: dict[str, dict] = {}
    for hit in hits:
        expanded[hit["chunk_id"]] = hit
        _expand_neighbors(hit, store, expanded)

    return list(expanded.values())


def retrieve(
    sub_queries: list["SubQuery"],
    store: "VectorStore",
    embedder: "Embedder",
    bm25: "BM25Index | None" = None,
    top_k: int = TOP_K,
) -> list[dict]:
    """Run multiple sub-queries and merge results, deduplicating by chunk_id."""
    seen: dict[str, dict] = {}
    for sq in sub_queries:
        for result in retrieve_for_subquery(sq, store, embedder, bm25=bm25, top_k=top_k):
            if result["chunk_id"] not in seen:
                seen[result["chunk_id"]] = result
    return list(seen.values())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_where(
    sub_query: "SubQuery",
    drop_section: bool = False,
    drop_year: bool = False,
    drop_company: bool = False,
) -> dict | None:
    """Build a Chroma where-filter from sub-query targets."""
    conditions = []
    if sub_query.target_company is not None and not drop_company:
        conditions.append({"company": {"$eq": sub_query.target_company}})
    if sub_query.target_year is not None and not drop_year:
        conditions.append({"year": {"$eq": sub_query.target_year}})
    if sub_query.target_section is not None and not drop_section:
        conditions.append({"section": {"$eq": sub_query.target_section}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _reciprocal_rank_fusion(
    vec_hits: list[dict],
    bm25_hits: list[dict],
    top_k: int,
) -> list[dict]:
    """Merge two ranked lists by RRF: score(c) = Σ 1 / (k + rank_in_list).

    Returns top_k chunks by fused score, preserving the original chunk shape
    from whichever list contributed first.
    """
    fused: dict[str, dict] = {}
    scores: dict[str, float] = {}

    for rank, hit in enumerate(vec_hits):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        fused.setdefault(cid, hit)

    for rank, hit in enumerate(bm25_hits):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        fused.setdefault(cid, hit)

    ranked = sorted(fused.items(), key=lambda kv: scores.get(kv[0], 0.0), reverse=True)
    return [hit for _, hit in ranked[:top_k]]


def _expand_neighbors(
    hit: dict,
    store: "VectorStore",
    seen: dict[str, dict],
) -> None:
    """Fetch chunk_index ± NEIGHBOR_WINDOW neighbors and add them to *seen*."""
    meta = hit["metadata"]
    idx = meta.get("chunk_index")
    section = meta.get("section")
    company = meta.get("company")
    year = meta.get("year")

    if idx is None or section is None or company is None or year is None:
        return

    lo = max(0, idx - NEIGHBOR_WINDOW)
    hi = idx + NEIGHBOR_WINDOW

    neighbors = store.get_by_index_range(
        section=section,
        company=company,
        year=year,
        lo=lo,
        hi=hi,
    )
    for nb in neighbors:
        if nb["chunk_id"] not in seen:
            seen[nb["chunk_id"]] = nb
