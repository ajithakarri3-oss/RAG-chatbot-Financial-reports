"""Ingestion orchestration: PDF → parsed pages → sections → chunks → embed → store."""
from __future__ import annotations

import logging

from ingestion.chunker import chunk_document
from ingestion.pdf_parser import parse_pdf
from ingestion.section_detector import SectionDetector
from retrieval.vector_store import Embedder, VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates the full ingestion flow for a single PDF."""

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self._store = store or VectorStore()
        self._embedder = embedder or Embedder()

    def run(self, pdf_path: str, confirmed_metadata: dict) -> int:
        """Ingest one PDF with already-confirmed metadata.

        Returns the number of chunks added to the store.
        """
        logger.info("Ingesting %s", pdf_path)

        # 1. Parse
        pages = parse_pdf(pdf_path)
        if not pages:
            logger.warning("No pages extracted from %s", pdf_path)
            return 0

        # 2. Detect sections
        detector = SectionDetector()
        detector.build_from_pages(pages)
        # Build section_map from the detector (TOC-based or empty → keyword fallback per page)
        section_map = detector._section_map
        if not section_map:
            # Keyword fallback: classify every page individually
            section_map = {}
            for page in pages:
                section = detector.get_section(page.page_number, page_text=page.text)
                section_map[(page.page_number, page.page_number)] = section

        # 3. Chunk
        meta = dict(confirmed_metadata)
        meta.setdefault("source_file", pdf_path)
        chunks = chunk_document(pages, section_map, meta)
        if not chunks:
            logger.warning("No chunks produced from %s", pdf_path)
            return 0

        # 4. Embed
        texts = [c.text for c in chunks]
        embeddings = self._embedder.encode_batch(texts)

        # 5. Store
        chunk_dicts = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        self._store.add_chunks(chunk_dicts, embeddings)

        logger.info("Added %d chunks from %s", len(chunks), pdf_path)
        return len(chunks)
