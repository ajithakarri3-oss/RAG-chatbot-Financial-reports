"""PDF text and table extraction (Epic 2).

Layers:
  1. PyMuPDF (fitz) for per-page prose text.
  2. pdfplumber for table detection and extraction.
  3. Header/footer heuristic: lines appearing on >80% of pages are stripped.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber

from config.settings import HEADER_FOOTER_FREQ_THRESHOLD, SCANNED_PAGE_MIN_CHARS

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    page_number: int      # 1-based
    text: str             # prose text, headers/footers stripped
    tables: list[str] = field(default_factory=list)  # each table as markdown
    source_file: str = ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_pdf(path: str | Path) -> list[PageContent]:
    """Parse a PDF into a list of PageContent objects (one per page)."""
    path = Path(path)
    source = path.name

    raw_texts = _extract_raw_texts(path)
    repeated = _find_repeated_lines(raw_texts)
    page_tables = _extract_tables(path, len(raw_texts))

    pages: list[PageContent] = []
    for i, raw_text in enumerate(raw_texts):
        clean = _strip_lines(raw_text, repeated)

        if len(clean.strip()) < SCANNED_PAGE_MIN_CHARS:
            logger.warning(
                "Page %d of %r yields <50 chars after cleaning — "
                "may be scanned/image-only, clearing text.",
                i + 1,
                source,
            )
            clean = ""

        pages.append(
            PageContent(
                page_number=i + 1,
                text=clean,
                tables=page_tables[i],
                source_file=source,
            )
        )

    return pages


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_raw_texts(path: Path) -> list[str]:
    texts: list[str] = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            texts.append(page.get_text())
    return texts


def _find_repeated_lines(raw_texts: list[str]) -> set[str]:
    """Return lines that appear on strictly more than HEADER_FOOTER_FREQ_THRESHOLD
    of the total pages — these are likely headers or footers."""
    n = len(raw_texts)
    if n <= 1:
        return set()

    counts: Counter[str] = Counter()
    for text in raw_texts:
        # Count each unique line only once per page.
        seen_on_page = set()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and stripped not in seen_on_page:
                counts[stripped] += 1
                seen_on_page.add(stripped)

    threshold = HEADER_FOOTER_FREQ_THRESHOLD * n
    return {line for line, cnt in counts.items() if cnt > threshold}


def _strip_lines(text: str, repeated: set[str]) -> str:
    kept = [ln for ln in text.splitlines() if ln.strip() not in repeated]
    return "\n".join(kept)


def _extract_tables(path: Path, n_pages: int) -> list[list[str]]:
    """Return a list (one entry per page) of lists of markdown-table strings."""
    result: list[list[str]] = [[] for _ in range(n_pages)]
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            if i >= n_pages:
                break
            raw_tables = page.extract_tables()
            if raw_tables:
                for tbl in raw_tables:
                    md = _table_to_markdown(tbl)
                    if md:
                        result[i].append(md)
    return result


def _table_to_markdown(table: list[list[str | None]]) -> str:
    if not table:
        return ""

    def clean_cell(cell: str | None) -> str:
        if cell is None:
            return ""
        return str(cell).replace("|", "\\|").replace("\n", " ").strip()

    rows = ["| " + " | ".join(clean_cell(c) for c in row) + " |" for row in table]
    if len(rows) >= 1:
        n_cols = max(len(row) for row in table)
        separator = "|" + "---|" * n_cols
        rows.insert(1, separator)

    return "\n".join(rows)
