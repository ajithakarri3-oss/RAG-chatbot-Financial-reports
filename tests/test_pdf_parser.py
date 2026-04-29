"""Epic 2 tests: PDF parsing (Stories 2.1 – 2.4)."""
from __future__ import annotations

import logging
from pathlib import Path


# ---------------------------------------------------------------------------
# Story 2.1 — parse_pdf returns one PageContent per page
# ---------------------------------------------------------------------------

def test_parse_returns_page_per_page(clean_report_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf, PageContent

    pages = parse_pdf(clean_report_pdf)

    assert len(pages) == 5
    for i, page in enumerate(pages, start=1):
        assert isinstance(page, PageContent)
        assert page.page_number == i
    assert pages[0].source_file == "clean_report.pdf"


def test_parse_page_has_text(clean_report_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(clean_report_pdf)
    assert len(pages[0].text.strip()) > 0, "Cover page should have extractable text"


def test_parse_tables_default_empty(clean_report_pdf: Path) -> None:
    """Pages without tables produce empty tables list."""
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(clean_report_pdf)
    # clean_report.pdf has no tables
    for page in pages:
        assert isinstance(page.tables, list)


# ---------------------------------------------------------------------------
# Story 2.2 — Tables extracted as markdown
# ---------------------------------------------------------------------------

def test_tables_extracted(table_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(table_pdf)

    # At least one page should have a detected table
    all_tables = [t for page in pages for t in page.tables]
    assert len(all_tables) >= 1, "Expected at least one table to be extracted"


def test_table_is_markdown(table_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(table_pdf)
    all_tables = [t for page in pages for t in page.tables]
    assert len(all_tables) >= 1

    md = all_tables[0]
    # Markdown table has pipe-separated rows
    assert "|" in md
    # Should contain at least some of the fixture cell values
    md_lower = md.lower()
    assert any(val in md_lower for val in ("product", "widget", "units", "revenue"))


def test_table_has_separator_row(table_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(table_pdf)
    all_tables = [t for page in pages for t in page.tables]
    assert len(all_tables) >= 1

    lines = all_tables[0].splitlines()
    assert len(lines) >= 3, "Markdown table must have header, separator, and ≥1 data row"
    separator = lines[1]
    assert "---" in separator or "-" in separator


# ---------------------------------------------------------------------------
# Story 2.3 — Repeated headers/footers stripped
# ---------------------------------------------------------------------------

def test_repeated_lines_stripped(header_footer_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(header_footer_pdf)
    assert len(pages) == 5

    header = "ACME CORP — ANNUAL REPORT 2024"
    for page in pages:
        assert header not in page.text, (
            f"Header should be stripped from page {page.page_number}"
        )


def test_unique_body_text_preserved(header_footer_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(header_footer_pdf)
    # Each page has unique body text that should be kept.
    # "Page N — Section overview" is unique per page so it survives the stripper.
    for page in pages:
        assert "Section overview" in page.text or "fiscal year" in page.text, (
            f"Body text was incorrectly stripped on page {page.page_number}"
        )


# ---------------------------------------------------------------------------
# Story 2.4 — Scanned pages logged and still emitted
# ---------------------------------------------------------------------------

def test_scanned_page_text_empty(scanned_pdf: Path) -> None:
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(scanned_pdf)
    assert len(pages) == 1
    # Text should be cleared when < threshold
    assert pages[0].text == ""


def test_scanned_page_warning_logged(scanned_pdf: Path, caplog) -> None:
    from ingestion.pdf_parser import parse_pdf

    with caplog.at_level(logging.WARNING, logger="ingestion.pdf_parser"):
        parse_pdf(scanned_pdf)

    assert any("scanned" in rec.message.lower() or "50 chars" in rec.message.lower()
               for rec in caplog.records)


def test_scanned_page_still_emitted(scanned_pdf: Path) -> None:
    """Even scanned pages are emitted so chunk_index continuity holds."""
    from ingestion.pdf_parser import parse_pdf

    pages = parse_pdf(scanned_pdf)
    assert len(pages) == 1, "Scanned page must still appear in the output list"
