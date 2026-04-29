"""ChromaDB vector store + sentence-transformers embedder (Epic 6)."""
from __future__ import annotations

from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from config.settings import CHROMA_PATH, EMBEDDING_DIM, EMBEDDING_MODEL

_COLLECTION_NAME = "annual_reports"


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

class Embedder:
    """Lazy-loaded sentence-transformers wrapper."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, text: str) -> list[float]:
        """Return a 384-dim vector for a single text string."""
        vec = self._load().encode(text, convert_to_numpy=True)
        return vec.tolist()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Return a list of 384-dim vectors (one per text)."""
        if not texts:
            return []
        vecs = self._load().encode(texts, convert_to_numpy=True)
        return [v.tolist() for v in vecs]


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorStore:
    """Thin wrapper around a ChromaDB persistent collection."""

    def __init__(self, path: str | None = None) -> None:
        db_path = path or str(CHROMA_PATH)
        self._client = chromadb.PersistentClient(path=db_path)
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert chunks with pre-computed embeddings."""
        if not chunks:
            return
        ids = [c["chunk_id"] for c in chunks]
        docs = [c["text"] for c in chunks]
        metas = [c["metadata"] for c in chunks]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metas,
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query(
        self,
        text: str,
        embedder: Embedder | None = None,
        where: dict | None = None,
        n_results: int = 5,
    ) -> list[dict]:
        """Return top-n results as list of {chunk_id, text, metadata, distance}.

        If *embedder* is None a temporary one is created (lazy singleton pattern
        means this is still cheap after the first call).
        """
        emb = embedder or Embedder()
        vec = emb.encode(text)

        kwargs: dict[str, Any] = {
            "query_embeddings": [vec],
            "n_results": min(n_results, self.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results = []
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            results.append({
                "chunk_id": cid,
                "text": doc,
                "metadata": meta,
                "distance": dist,
            })
        return results

    def get_by_index_range(
        self,
        section: str,
        company: str,
        year: int,
        lo: int,
        hi: int,
    ) -> list[dict]:
        """Fetch chunks whose chunk_index is in [lo, hi] for a given section/company/year."""
        where = {
            "$and": [
                {"section": {"$eq": section}},
                {"company": {"$eq": company}},
                {"year": {"$eq": year}},
                {"chunk_index": {"$gte": lo}},
                {"chunk_index": {"$lte": hi}},
            ]
        }
        raw = self._collection.get(where=where, include=["documents", "metadatas"])

        results = []
        for cid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
            results.append({"chunk_id": cid, "text": doc, "metadata": meta})
        return results

    def get(self, where: dict) -> list[dict]:
        """Generic metadata-only get."""
        raw = self._collection.get(where=where, include=["documents", "metadatas"])
        return [
            {"chunk_id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"])
        ]

    def count(self) -> int:
        return self._collection.count()

    # ------------------------------------------------------------------
    # Destructive
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Drop the entire collection and recreate it empty."""
        self._client.delete_collection(name=_COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
