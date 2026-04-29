"""BM25 lexical index — companion to the vector store for hybrid retrieval.

In-memory only; rebuilt at app start by reading chunks from Chroma.
Tokenizer keeps digits, currency tokens, and short financial codes.
"""
from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[A-Za-z0-9.\-]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on whitespace + punctuation, drop one-char tokens.

    Keeps digits and currency anchors like "81.5", "inr", "q3", "fy26".
    """
    if not text:
        return []
    raw = _TOKEN_RE.findall(text.lower())
    return [t for t in raw if len(t) > 1]


class BM25Index:
    """In-memory BM25 index over chunk documents.

    Mirrors the public surface of VectorStore.query so the retriever can call
    either backend uniformly.
    """

    def __init__(self) -> None:
        self._chunk_ids: list[str] = []
        self._tokens: list[list[str]] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._bm25: BM25Okapi | None = None

    # ------------------------------------------------------------------
    # Build / update
    # ------------------------------------------------------------------

    def build(self, chunks: list[dict]) -> None:
        """Replace any existing index with chunks from scratch."""
        self._chunk_ids = []
        self._tokens = []
        self._docs = []
        self._metas = []
        self._bm25 = None
        if chunks:
            self.add(chunks)

    def add(self, chunks: list[dict]) -> None:
        """Append chunks and rebuild the BM25 model.

        rank_bm25 doesn't support incremental updates — we rebuild on each add,
        which is fine at the corpus size we expect (a few thousand chunks).
        """
        for c in chunks:
            self._chunk_ids.append(c["chunk_id"])
            self._docs.append(c["text"])
            self._metas.append(c.get("metadata", {}))
            self._tokens.append(_tokenize(c["text"]))
        if self._tokens:
            self._bm25 = BM25Okapi(self._tokens)

    def remove_all(self) -> None:
        """Drop everything."""
        self._chunk_ids = []
        self._tokens = []
        self._docs = []
        self._metas = []
        self._bm25 = None

    def count(self) -> int:
        return len(self._chunk_ids)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        text: str,
        where: dict | None = None,
        n_results: int = 5,
    ) -> list[dict]:
        """Return top-n hits as [{chunk_id, text, metadata, score}]."""
        if self._bm25 is None or not self._chunk_ids:
            return []

        q_tokens = _tokenize(text)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)

        # Rank all chunks by score desc, then post-filter by metadata.
        # Note: BM25 scores can be negative when a query term appears in every
        # document (low/negative IDF). Don't pre-filter on sign — rank as-is.
        ranked: list[tuple[int, float]] = sorted(
            enumerate(scores),
            key=lambda pair: pair[1],
            reverse=True,
        )

        results: list[dict] = []
        for idx, score in ranked:
            if where is not None and not _meta_matches(self._metas[idx], where):
                continue
            results.append({
                "chunk_id": self._chunk_ids[idx],
                "text": self._docs[idx],
                "metadata": self._metas[idx],
                "score": float(score),
            })
            if len(results) >= n_results:
                break
        return results


# ---------------------------------------------------------------------------
# Chroma-style $eq / $and metadata matcher
# ---------------------------------------------------------------------------

def _meta_matches(meta: dict, where: dict) -> bool:
    """Evaluate Chroma-shaped metadata filter against a single chunk's metadata.

    Supports {"key": value}, {"key": {"$eq": value}}, {"$and": [...]}.
    """
    if "$and" in where:
        return all(_meta_matches(meta, sub) for sub in where["$and"])

    for key, condition in where.items():
        if isinstance(condition, dict):
            for op, expected in condition.items():
                if op == "$eq":
                    if meta.get(key) != expected:
                        return False
                else:
                    # Unsupported op → treat as non-match to be safe
                    return False
        else:
            if meta.get(key) != condition:
                return False
    return True


# ---------------------------------------------------------------------------
# Helpers for app/registry rebuild
# ---------------------------------------------------------------------------

def build_from_chroma(store: Any) -> "BM25Index":
    """Construct a BM25Index by reading every chunk back from a VectorStore."""
    idx = BM25Index()
    if store.count() == 0:
        return idx
    raw = store._collection.get(include=["documents", "metadatas"])
    chunks = [
        {"chunk_id": cid, "text": doc, "metadata": meta}
        for cid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"])
    ]
    idx.build(chunks)
    return idx
