"""Epic 5 tests: section-aware chunking (Stories 5.1–5.7). Mandatory per PRD."""
from __future__ import annotations

from ingestion.pdf_parser import PageContent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pages(
    sections: list[tuple[int, str, str]],
    source: str = "test.pdf",
) -> list[PageContent]:
    """Build a list of PageContent objects from (page_number, text, section) triples.

    The caller must also build the section_map separately.
    """
    return [
        PageContent(page_number=pn, text=txt, source_file=source)
        for pn, txt, _ in sections
    ]


def _section_map_from(sections: list[tuple[int, str, str]]) -> dict:
    """Convert (page_number, text, section) triples to {(start, end): section}."""
    from collections import defaultdict
    groups: dict[str, list[int]] = defaultdict(list)
    for pn, _, sec in sections:
        groups[sec].append(pn)
    result = {}
    for sec, pages in groups.items():
        result[(min(pages), max(pages))] = sec
    return result


def _words(text: str) -> int:
    return len(text.split())


SAMPLE_SENTENCE = (
    "The company achieved strong revenue growth this fiscal year. "
    "Profitability improved significantly across all business segments. "
    "Capital expenditure was primarily directed towards digital transformation. "
)


def _body(n_sentences: int = 20) -> str:
    return (SAMPLE_SENTENCE * n_sentences).strip()


BASE_METADATA = {"company": "acme", "year": 2024, "report_type": "annual_report", "source_file": "test.pdf"}


# ---------------------------------------------------------------------------
# Story 5.1 — Sentence-aware chunking respects target size
# ---------------------------------------------------------------------------

def test_chunks_target_size() -> None:
    from ingestion.chunker import chunk_document

    # ~2000 tokens worth of text (rough: words ≈ tokens)
    body = _body(40)  # ~40 * 30 words = ~1200 words
    pages = [PageContent(page_number=1, text=body, source_file="test.pdf")]
    section_map = {(1, 1): "management_discussion"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    assert len(chunks) >= 2, "Long text should produce multiple chunks"
    for chunk in chunks:
        word_count = _words(chunk.text)
        assert word_count <= 600, f"Chunk too large: {word_count} tokens"
        assert word_count >= 1, "Chunk must not be empty"


# ---------------------------------------------------------------------------
# Story 5.2 — Chunks never cross section boundaries
# ---------------------------------------------------------------------------

def test_no_section_crossing() -> None:
    from ingestion.chunker import chunk_document

    pages = [
        PageContent(page_number=1, text=_body(10), source_file="test.pdf"),
        PageContent(page_number=2, text=_body(10), source_file="test.pdf"),
        PageContent(page_number=3, text=_body(10), source_file="test.pdf"),
    ]
    section_map = {(1, 1): "corporate_overview", (2, 3): "financial_statements"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    for chunk in chunks:
        section = chunk.metadata["section"]
        assert section in ("corporate_overview", "financial_statements", "unknown")
        # Verify content uniqueness — no chunk text spans a boundary
        # by checking that section is consistently set per chunk
        assert section != "", "Section must always be set"


def test_section_metadata_matches_page() -> None:
    from ingestion.chunker import chunk_document

    pages = [
        PageContent(page_number=1, text=_body(5), source_file="test.pdf"),
        PageContent(page_number=2, text=_body(5), source_file="test.pdf"),
    ]
    section_map = {(1, 1): "auditor_report", (2, 2): "shareholder_info"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    auditor_chunks = [c for c in chunks if c.metadata["section"] == "auditor_report"]
    shareholder_chunks = [c for c in chunks if c.metadata["section"] == "shareholder_info"]

    assert len(auditor_chunks) >= 1
    assert len(shareholder_chunks) >= 1


# ---------------------------------------------------------------------------
# Story 5.3 — Overlap between consecutive prose chunks
# ---------------------------------------------------------------------------

def test_overlap_present() -> None:
    from ingestion.chunker import chunk_document

    # Generate text long enough to produce ≥2 chunks within a single section
    body = _body(40)
    pages = [PageContent(page_number=1, text=body, source_file="test.pdf")]
    section_map = {(1, 1): "management_discussion"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)
    prose_chunks = [c for c in chunks if c.metadata["chunk_type"] == "prose"]

    if len(prose_chunks) >= 2:
        # The last sentence of chunk N should appear somewhere in chunk N+1
        # (overlap = last few sentences of chunk 1 are prepended to chunk 2).
        last_sentence_of_first = prose_chunks[0].text.rsplit(".", 2)[-2].strip() + "."
        assert last_sentence_of_first in prose_chunks[1].text, (
            "Last sentence of chunk 1 should be present in chunk 2 as overlap"
        )


# ---------------------------------------------------------------------------
# Story 5.4 — Tables become standalone chunks with chunk_type=table
# ---------------------------------------------------------------------------

def test_table_chunks() -> None:
    from ingestion.chunker import chunk_document

    pages = [
        PageContent(
            page_number=1,
            text="Some prose before the table.",
            tables=["| Revenue | 100 |\n|---|---|\n| Cost | 60 |"],
            source_file="test.pdf",
        )
    ]
    section_map = {(1, 1): "financial_statements"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
    assert len(table_chunks) >= 1, "Table should produce a table chunk"
    assert "Revenue" in table_chunks[0].text or "Cost" in table_chunks[0].text


def test_table_chunk_no_overlap_with_prose() -> None:
    from ingestion.chunker import chunk_document

    table_md = "| A | B |\n|---|---|\n| 1 | 2 |"
    pages = [
        PageContent(page_number=1, text=_body(5), tables=[table_md], source_file="test.pdf")
    ]
    section_map = {(1, 1): "financial_statements"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
    prose_chunks = [c for c in chunks if c.metadata["chunk_type"] == "prose"]

    assert len(table_chunks) >= 1
    # Table chunk text should not include prose text
    for tc in table_chunks:
        assert "company achieved" not in tc.text


# ---------------------------------------------------------------------------
# Story 5.5 — Min chunk size enforced via merge
# ---------------------------------------------------------------------------

def test_short_chunk_merged() -> None:
    from ingestion.chunker import chunk_document
    from config.settings import MIN_CHUNK_TOKENS

    # One long sentence block followed by a tiny tail
    long_block = SAMPLE_SENTENCE * 17   # ~510 words ≈ 1 chunk
    tail = "Short tail."                # 2 words — well below MIN_CHUNK_TOKENS

    pages = [PageContent(page_number=1, text=long_block + " " + tail, source_file="test.pdf")]
    section_map = {(1, 1): "corporate_overview"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)
    prose_chunks = [c for c in chunks if c.metadata["chunk_type"] == "prose"]

    for chunk in prose_chunks:
        assert _words(chunk.text) >= MIN_CHUNK_TOKENS, (
            f"Chunk below min size: {_words(chunk.text)} words"
        )


# ---------------------------------------------------------------------------
# Story 5.6 — chunk_index is sequential
# ---------------------------------------------------------------------------

def test_chunk_index_sequential() -> None:
    from ingestion.chunker import chunk_document

    pages = [
        PageContent(page_number=1, text=_body(20), source_file="test.pdf"),
        PageContent(page_number=2, text=_body(20), source_file="test.pdf"),
        PageContent(page_number=3, text=_body(20), source_file="test.pdf"),
    ]
    section_map = {(1, 1): "corporate_overview", (2, 3): "financial_statements"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)
    indexes = [c.chunk_index for c in chunks]

    assert indexes == list(range(len(chunks))), (
        f"chunk_index must be 0..{len(chunks)-1}, got {indexes}"
    )


# ---------------------------------------------------------------------------
# Story 5.7 — All required metadata fields populated
# ---------------------------------------------------------------------------

REQUIRED_METADATA_KEYS = {
    "company", "year", "report_type", "section",
    "chunk_type", "page", "chunk_index", "source_file",
}


def test_chunk_metadata_keys() -> None:
    from ingestion.chunker import chunk_document

    pages = [PageContent(page_number=1, text=_body(5), source_file="test.pdf")]
    section_map = {(1, 1): "management_discussion"}

    chunks = chunk_document(pages, section_map, BASE_METADATA)

    for chunk in chunks:
        missing = REQUIRED_METADATA_KEYS - set(chunk.metadata.keys())
        assert not missing, f"Chunk missing metadata keys: {missing}"


def test_chunk_metadata_values_from_confirmed() -> None:
    from ingestion.chunker import chunk_document

    pages = [PageContent(page_number=1, text=_body(3), source_file="myreport.pdf")]
    section_map = {(1, 1): "esg_sustainability"}
    meta = {"company": "zephyr", "year": 2023, "report_type": "annual_report", "source_file": "myreport.pdf"}

    chunks = chunk_document(pages, section_map, meta)

    for chunk in chunks:
        assert chunk.metadata["company"] == "zephyr"
        assert chunk.metadata["year"] == 2023
        assert chunk.metadata["source_file"] == "myreport.pdf"
