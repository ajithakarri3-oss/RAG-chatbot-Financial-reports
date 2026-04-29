"""Section-aware chunking with sentence boundaries (Epic 5).

Rules (from PRD §5.4):
1. Never cross section boundaries.
2. Target ~500 tokens (approximated as words).
3. ~50-token overlap from the end of the previous chunk.
4. Sentence-aware splitting — never cut mid-sentence.
5. Each table becomes its own chunk (chunk_type=table), no overlap.
6. Chunks < MIN_CHUNK_TOKENS are merged into the previous chunk in the same section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from config.settings import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS, MIN_CHUNK_TOKENS

if TYPE_CHECKING:
    from ingestion.pdf_parser import PageContent


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict
    chunk_index: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_document(
    pages: list["PageContent"],
    section_map: dict[tuple[int, int], str],
    confirmed_metadata: dict,
) -> list[Chunk]:
    """Convert parsed pages into a flat list of Chunk objects."""
    # Group pages by section in page-number order.
    section_groups = _group_pages_by_section(pages, section_map)

    all_chunks: list[Chunk] = []
    global_index = 0

    for section_name, group_pages in section_groups:
        prose_chunks, table_chunks = _chunk_section(
            group_pages, section_name, confirmed_metadata, global_index
        )
        # Table chunks come after prose chunks for the same page group;
        # they are interleaved by page order inside _chunk_section.
        combined = prose_chunks + table_chunks
        # Re-assign indexes in page-order insertion order.
        for chunk in combined:
            chunk.chunk_index = global_index
            chunk.metadata["chunk_index"] = global_index
            global_index += 1
        all_chunks.extend(combined)

    # Final sequential pass to make chunk_index monotonically correct
    # and give every chunk a unique ID.
    company = confirmed_metadata.get("company", "unknown")
    year = confirmed_metadata.get("year", 0)
    for i, chunk in enumerate(all_chunks):
        chunk.chunk_index = i
        chunk.metadata["chunk_index"] = i
        chunk.chunk_id = f"{company}_{year}_{i}"

    return all_chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _group_pages_by_section(
    pages: list["PageContent"],
    section_map: dict[tuple[int, int], str],
) -> list[tuple[str, list["PageContent"]]]:
    """Assign each page to a section and collect consecutive same-section pages.

    Returns a list of (section_name, [pages]) tuples in document order.
    """
    def lookup(page_number: int) -> str:
        for (start, end), sec in section_map.items():
            if start <= page_number <= end:
                return sec
        return "unknown"

    groups: list[tuple[str, list["PageContent"]]] = []
    current_section: str | None = None
    current_group: list["PageContent"] = []

    for page in sorted(pages, key=lambda p: p.page_number):
        sec = lookup(page.page_number)
        if sec != current_section:
            if current_group:
                groups.append((current_section, current_group))  # type: ignore[arg-type]
            current_section = sec
            current_group = [page]
        else:
            current_group.append(page)

    if current_group:
        groups.append((current_section, current_group))  # type: ignore[arg-type]

    return groups


def _chunk_section(
    pages: list["PageContent"],
    section: str,
    meta: dict,
    start_index: int,
) -> tuple[list[Chunk], list[Chunk]]:
    """Return (prose_chunks, table_chunks) for a section's pages."""
    prose_chunks: list[Chunk] = []
    table_chunks: list[Chunk] = []
    overlap_sentences: list[str] = []

    for page in pages:
        # --- table chunks ---
        for tbl_md in (page.tables or []):
            if not tbl_md.strip():
                continue
            tc = _make_chunk(
                text=tbl_md,
                page=page.page_number,
                section=section,
                chunk_type="table",
                index=0,  # re-indexed later
                meta=meta,
            )
            table_chunks.append(tc)

        # --- prose chunks ---
        if not page.text.strip():
            continue

        sentences = _split_sentences(page.text)
        if not sentences:
            continue

        # Prepend overlap from the previous chunk.
        working_sentences = overlap_sentences + sentences
        overlap_sentences = []

        current: list[str] = []
        current_words = 0

        for sent in working_sentences:
            sent_words = len(sent.split())
            if current_words + sent_words > CHUNK_SIZE_TOKENS and current:
                chunk_text = " ".join(current)
                prose_chunks.append(
                    _make_chunk(chunk_text, page.page_number, section, "prose", 0, meta)
                )
                # Seed overlap from the end of this chunk.
                overlap_sentences = _last_n_words_as_sentences(current, CHUNK_OVERLAP_TOKENS)
                current = overlap_sentences + [sent]
                current_words = sum(len(s.split()) for s in current)
            else:
                current.append(sent)
                current_words += sent_words

        if current:
            leftover_words = sum(len(s.split()) for s in current)
            # Merge tiny leftovers into the previous prose chunk.
            if leftover_words < MIN_CHUNK_TOKENS and prose_chunks:
                prose_chunks[-1].text += " " + " ".join(current)
                prose_chunks[-1].metadata["page"] = page.page_number
            else:
                prose_chunks.append(
                    _make_chunk(" ".join(current), page.page_number, section, "prose", 0, meta)
                )
            overlap_sentences = _last_n_words_as_sentences(current, CHUNK_OVERLAP_TOKENS)

    return prose_chunks, table_chunks


def _make_chunk(
    text: str,
    page: int,
    section: str,
    chunk_type: str,
    index: int,
    meta: dict,
) -> Chunk:
    company = meta.get("company", "unknown")
    year = meta.get("year", 0)
    chunk_id = f"{company}_{year}_{index}"
    metadata = {
        "company": meta.get("company"),
        "year": meta.get("year"),
        "report_type": meta.get("report_type"),
        "section": section,
        "chunk_type": chunk_type,
        "page": page,
        "chunk_index": index,
        "source_file": meta.get("source_file"),
    }
    return Chunk(chunk_id=chunk_id, text=text.strip(), metadata=metadata, chunk_index=index)


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences at '.', '!', '?' boundaries."""
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if s.strip()]


def _last_n_words_as_sentences(sentences: list[str], n_words: int) -> list[str]:
    """Return the last sentences that collectively contain ~n_words."""
    result: list[str] = []
    total = 0
    for sent in reversed(sentences):
        words = len(sent.split())
        if total + words > n_words and result:
            break
        result.insert(0, sent)
        total += words
        if total >= n_words:
            break
    return result
