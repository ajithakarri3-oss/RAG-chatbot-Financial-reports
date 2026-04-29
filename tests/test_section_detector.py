"""Epic 4 tests: section detection (Stories 4.1–4.4)."""
from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Story 4.1 — Keyword classifier
# ---------------------------------------------------------------------------

def test_classify_financial_page() -> None:
    from ingestion.section_detector import classify_page_by_keywords

    text = (
        "Balance sheet as at March 31, 2024. "
        "Statement of profit and loss for the year ended March 31, 2024. "
        "Notes to the financial statements including significant accounting policies."
    )
    section, score = classify_page_by_keywords(text)
    assert section == "financial_statements"
    assert score > 0


def test_classify_empty_page_is_unknown() -> None:
    from ingestion.section_detector import classify_page_by_keywords

    section, score = classify_page_by_keywords("")
    assert section == "unknown"
    assert score == 0.0


def test_classify_management_discussion() -> None:
    from ingestion.section_detector import classify_page_by_keywords

    text = (
        "Management Discussion and Analysis. "
        "Industry overview and business performance. "
        "Risk factors and risk management strategies."
    )
    section, _ = classify_page_by_keywords(text)
    assert section == "management_discussion"


def test_classify_auditor_report() -> None:
    from ingestion.section_detector import classify_page_by_keywords

    text = (
        "Independent Auditor's Report to the members. "
        "Basis for opinion. We have audited the standalone financial statements. "
        "Key audit matters and going concern."
    )
    section, _ = classify_page_by_keywords(text)
    assert section == "auditor_report"


# ---------------------------------------------------------------------------
# Story 4.2 — TOC page detection
# ---------------------------------------------------------------------------

def test_is_toc_page_with_enough_entries() -> None:
    from ingestion.section_detector import is_toc_page

    toc_text = "\n".join([
        "Chairman's Message .................. 5",
        "Management Discussion ............... 20",
        "Corporate Governance ................ 45",
        "Financial Statements ................ 80",
        "Auditor's Report .................... 120",
        "Shareholder Information ............. 135",
    ])
    assert is_toc_page(toc_text) is True


def test_is_toc_page_too_few_entries() -> None:
    from ingestion.section_detector import is_toc_page

    sparse = "Chairman's Message ... 5\nSome other text without page numbers."
    assert is_toc_page(sparse) is False


def test_is_toc_page_plain_text() -> None:
    from ingestion.section_detector import is_toc_page

    body = (
        "The company achieved strong revenue growth in FY2024. "
        "Profitability improved across all segments."
    )
    assert is_toc_page(body) is False


# ---------------------------------------------------------------------------
# Story 4.3 — TOC parsing builds section_map
# ---------------------------------------------------------------------------

def test_parse_toc_builds_section_map() -> None:
    from ingestion.section_detector import parse_toc_entries, map_toc_to_sections

    toc_text = "\n".join([
        "Chairman's Message .................. 5",
        "Management Discussion and Analysis .. 20",
        "Financial Statements ................ 80",
        "Auditor's Report .................... 120",
    ])
    entries = parse_toc_entries(toc_text)
    assert len(entries) >= 2

    page_numbers = [e["page"] for e in entries]
    assert 5 in page_numbers or 20 in page_numbers

    section_map = map_toc_to_sections(entries, total_pages=150)
    # Check that financial statements section was mapped
    all_sections = list(section_map.values())
    assert "financial_statements" in all_sections or "management_discussion" in all_sections


# ---------------------------------------------------------------------------
# Story 4.4 — get_section API (TOC-first + keyword fallback)
# ---------------------------------------------------------------------------

def test_get_section_uses_toc_map() -> None:
    from ingestion.section_detector import SectionDetector
    from ingestion.pdf_parser import PageContent

    detector = SectionDetector()
    # Manually inject a section map
    detector._section_map = {(1, 10): "corporate_overview", (11, 50): "financial_statements"}

    assert detector.get_section(1) == "corporate_overview"
    assert detector.get_section(5) == "corporate_overview"
    assert detector.get_section(11) == "financial_statements"
    assert detector.get_section(30) == "financial_statements"


def test_get_section_fallback_to_keywords() -> None:
    from ingestion.section_detector import SectionDetector

    detector = SectionDetector()
    detector._section_map = {}  # no TOC map → pure keyword fallback

    page_text = (
        "Independent Auditor's Report. We have audited these financial statements. "
        "Basis for opinion: chartered accountants, firm registration number."
    )
    result = detector.get_section(99, page_text=page_text)
    assert result == "auditor_report"


def test_get_section_returns_unknown_for_blank_fallback() -> None:
    from ingestion.section_detector import SectionDetector

    detector = SectionDetector()
    detector._section_map = {}

    result = detector.get_section(99, page_text="")
    assert result == "unknown"


def test_build_from_pages_uses_toc_when_available() -> None:
    """build_from_pages should detect the TOC and populate the section map."""
    from ingestion.section_detector import SectionDetector
    from ingestion.pdf_parser import PageContent

    toc_text = "\n".join([
        "Chairman's Message .................. 3",
        "Management Discussion ............... 10",
        "Corporate Governance ................ 35",
        "Financial Statements ................ 50",
        "Auditor's Report .................... 120",
        "Shareholder Information ............. 140",
    ])
    pages = [
        PageContent(page_number=1, text="Annual Report 2024", source_file="test.pdf"),
        PageContent(page_number=2, text=toc_text, source_file="test.pdf"),
        PageContent(page_number=3, text="Dear Shareholders,", source_file="test.pdf"),
    ]
    detector = SectionDetector()
    detector.build_from_pages(pages)

    # TOC was found on page 2 → section_map should be populated
    assert len(detector._section_map) > 0
