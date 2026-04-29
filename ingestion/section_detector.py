"""Layer-2 section metadata: TOC parsing + keyword fallback (Epic 4).

Two-pass detection:
  Pass 1 — scan pages 2–8 for a table of contents; build page-range → section map.
  Pass 2 — for pages not covered by the map, classify by keyword density.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from config.settings import TOC_PAGE_MIN_LINES, TOC_SCAN_PAGES
from config.section_taxonomy import SECTION_KEYWORDS, SECTIONS

if TYPE_CHECKING:
    from ingestion.pdf_parser import PageContent


# ---------------------------------------------------------------------------
# Keyword classification (Story 4.1)
# ---------------------------------------------------------------------------

def classify_page_by_keywords(page_text: str) -> tuple[str, float]:
    """Return (section_name, confidence_score).

    Confidence = matched_keywords / total_keywords_for_that_section,
    normalised so sections with more keywords don't automatically win.
    """
    if not page_text.strip():
        return ("unknown", 0.0)

    page_lower = page_text.lower()
    scores: dict[str, float] = {}

    for section, keywords in SECTION_KEYWORDS.items():
        matches = sum(1 for kw in keywords if kw in page_lower)
        if matches > 0:
            scores[section] = matches / len(keywords)

    if not scores:
        return ("unknown", 0.0)

    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    return (best, scores[best])


# ---------------------------------------------------------------------------
# TOC detection helpers (Stories 4.2 – 4.3)
# ---------------------------------------------------------------------------

_TOC_LINE_RE = re.compile(
    r"^(.+?)\s*[.\-_·]{2,}\s*(\d{1,4})\s*$|^(.+?)\s{2,}(\d{1,4})\s*$",
    re.MULTILINE,
)


def is_toc_page(page_text: str) -> bool:
    """Return True when a page looks like a table of contents.

    Heuristic: at least TOC_PAGE_MIN_LINES lines match '<title> ... <number>'.
    """
    matches = _TOC_LINE_RE.findall(page_text)
    return len(matches) >= TOC_PAGE_MIN_LINES


def parse_toc_entries(toc_text: str) -> list[dict]:
    """Extract {title, page} dicts from a TOC page."""
    entries: list[dict] = []
    for m in _TOC_LINE_RE.finditer(toc_text):
        # Group layout: (title1, page1, title2, page2) — one pair is filled.
        title = (m.group(1) or m.group(3) or "").strip()
        page_str = (m.group(2) or m.group(4) or "").strip()
        if title and page_str:
            try:
                entries.append({"title": title, "page": int(page_str)})
            except ValueError:
                pass
    return entries


def _classify_toc_title(title: str) -> str:
    """Map a TOC entry title to a section from the taxonomy."""
    title_lower = title.lower()
    scores: dict[str, int] = {}
    for section, keywords in SECTION_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in title_lower)
        if hits:
            scores[section] = hits
    if not scores:
        return "unknown"
    return max(scores, key=scores.get)  # type: ignore[arg-type]


def map_toc_to_sections(
    entries: list[dict], total_pages: int
) -> dict[tuple[int, int], str]:
    """Convert TOC entries to {(start_page, end_page): section_name} mapping."""
    if not entries:
        return {}

    # Sort entries by page number.
    sorted_entries = sorted(entries, key=lambda e: e["page"])

    section_map: dict[tuple[int, int], str] = {}
    for i, entry in enumerate(sorted_entries):
        start = entry["page"]
        end = (
            sorted_entries[i + 1]["page"] - 1
            if i + 1 < len(sorted_entries)
            else total_pages
        )
        if start > end:
            end = start
        section = _classify_toc_title(entry["title"])
        section_map[(start, end)] = section

    return section_map


# ---------------------------------------------------------------------------
# SectionDetector (Story 4.4)
# ---------------------------------------------------------------------------

class SectionDetector:
    """Stateful detector: call build_from_pages(), then get_section(n)."""

    def __init__(self) -> None:
        self._section_map: dict[tuple[int, int], str] = {}
        self._page_text_cache: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Build phase (call once per document)
    # ------------------------------------------------------------------

    def build_from_pages(self, pages: list["PageContent"]) -> None:
        """Pass 1: scan TOC pages; cache page text for keyword fallback."""
        self._section_map = {}
        self._page_text_cache = {p.page_number: p.text for p in pages}

        total_pages = max((p.page_number for p in pages), default=1)
        toc_start, toc_end = TOC_SCAN_PAGES

        for page in pages:
            if toc_start <= page.page_number <= toc_end and is_toc_page(page.text):
                entries = parse_toc_entries(page.text)
                if entries:
                    self._section_map = map_toc_to_sections(entries, total_pages)
                    break  # first TOC page is enough

    # ------------------------------------------------------------------
    # Query phase
    # ------------------------------------------------------------------

    def get_section(self, page_number: int, page_text: str | None = None) -> str:
        """Return the section tag for a given page number.

        Checks the TOC-derived section_map first; falls back to keyword
        classification if the page is not covered.
        """
        for (start, end), section in self._section_map.items():
            if start <= page_number <= end:
                return section

        # Keyword fallback
        text = page_text
        if text is None:
            text = self._page_text_cache.get(page_number, "")
        section, _ = classify_page_by_keywords(text)
        return section
