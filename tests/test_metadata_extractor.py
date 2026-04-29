"""Epic 3 tests: hard metadata extraction + DocumentRegistry (Stories 3.1–3.9)."""
from __future__ import annotations

from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Story 3.1 — Company via font size
# ---------------------------------------------------------------------------

def test_extract_from_font_size(tmp_path: Path) -> None:
    """Largest-font text on the cover page is the company name."""
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import A4
    from ingestion.metadata_extractor import extract_from_font_size

    pdf = tmp_path / "cover.pdf"
    c = rl_canvas.Canvas(str(pdf), pagesize=A4)
    _, h = A4
    c.setFont("Helvetica-Bold", 28)
    c.drawString(72, h - 100, "Acme Corp")
    c.setFont("Helvetica", 12)
    c.drawString(72, h - 130, "Building a better tomorrow.")
    c.showPage()
    c.save()

    result = extract_from_font_size(str(pdf))
    assert result is not None
    assert "acme" in result.lower() or "Acme" in result


def test_extract_from_font_size_ignores_short_strings(tmp_path: Path) -> None:
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import A4
    from ingestion.metadata_extractor import extract_from_font_size

    pdf = tmp_path / "short.pdf"
    c = rl_canvas.Canvas(str(pdf), pagesize=A4)
    _, h = A4
    c.setFont("Helvetica-Bold", 28)
    c.drawString(72, h - 100, "AB")          # too short (<3 chars)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(72, h - 140, "Foobar Industries")
    c.setFont("Helvetica", 12)
    c.drawString(72, h - 170, "body text")
    c.showPage()
    c.save()

    result = extract_from_font_size(str(pdf))
    assert result is not None
    # "AB" should be skipped; next best is "Foobar Industries"
    assert "foobar" in result.lower() or "Foobar" in result


# ---------------------------------------------------------------------------
# Story 3.2 — Company via legal entity pattern
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected_fragment", [
    ("Foobar Limited is pleased to present", "Foobar"),
    ("ACME Corporation Annual Report", "ACME"),
    ("XYZ Technologies Inc. 2024", "XYZ Technologies"),
    ("Zephyr Bank Limited Annual Report 2024", "Zephyr Bank"),
])
def test_extract_from_legal_entity(text: str, expected_fragment: str) -> None:
    from ingestion.metadata_extractor import extract_from_legal_entity

    result = extract_from_legal_entity(text)
    assert result is not None
    assert expected_fragment.lower() in result.lower()


@pytest.mark.parametrize("text", [
    "The Company Limited reported strong growth.",
    "Reserve Bank Limited holds the funds.",
    "Under the Companies Act the board resolved.",
])
def test_extract_from_legal_entity_filters_false_positives(text: str) -> None:
    from ingestion.metadata_extractor import extract_from_legal_entity

    result = extract_from_legal_entity(text)
    assert result is None


# ---------------------------------------------------------------------------
# Story 3.3 — Company via CIN line
# ---------------------------------------------------------------------------

def test_extract_from_cin_line_above() -> None:
    from ingestion.metadata_extractor import extract_from_cin

    text = "Foobar Industries\nCIN: L12345MH2000PLC123456\nSome other text"
    result = extract_from_cin(text)
    assert result is not None
    assert "foobar" in result.lower() or "Foobar" in result


def test_extract_from_cin_same_line() -> None:
    from ingestion.metadata_extractor import extract_from_cin

    text = "Acme Corp CIN: U23456KA2001PLC999999"
    result = extract_from_cin(text)
    assert result is not None
    assert "acme" in result.lower() or "Acme" in result


def test_extract_from_cin_no_cin_returns_none() -> None:
    from ingestion.metadata_extractor import extract_from_cin

    result = extract_from_cin("No CIN here, just regular text.")
    assert result is None


# ---------------------------------------------------------------------------
# Story 3.4 — Company via filename fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filename,expected", [
    ("infosys_annual_report_2024.pdf", "infosys"),
    ("TCS_AR_2024.pdf", "TCS"),
    ("hdfc_bank_ar_2023-24.pdf", "hdfc bank"),
])
def test_extract_from_filename(filename: str, expected: str) -> None:
    from ingestion.metadata_extractor import extract_from_filename

    result = extract_from_filename(filename)
    assert result is not None
    assert expected.lower() in result.lower()


# ---------------------------------------------------------------------------
# Frequency-based orchestrator (sole strategy)
# ---------------------------------------------------------------------------

def test_extract_company_name_frequency_picks_dominant() -> None:
    """Most-mentioned capitalized name across pages wins."""
    from ingestion.metadata_extractor import extract_company_name

    pages = [
        # Page 1 — cover-style: company name dominates, exchange names appear once
        "Indus Towers Limited\nQ3 FY26 Earnings Conference Call\n"
        "BSE Limited (Symbol: INDUSTOWER)\nNational Stock Exchange",
        # Page 2 — body
        "Indus Towers continues to expand colocation across India.\n"
        "Indus Towers reported strong revenue growth.",
        # Page 3 — disclaimer
        "Forward Looking Statements\nIndus Towers Limited makes no representation.",
    ]
    name, confidence, method = extract_company_name(pages)
    assert name == "indus towers"
    assert confidence == 0.85
    assert method == "frequency"


def test_extract_company_name_drops_known_false_positives() -> None:
    """BSE/NSE/RBI even if highly frequent should never win."""
    from ingestion.metadata_extractor import extract_company_name

    pages = [
        "BSE Limited\nBSE Limited\nBSE Limited\nBSE Limited\n"
        "Acme Industries appears once.",
    ]
    name, _, _ = extract_company_name(pages)
    # BSE filtered → Acme wins (or returns None if Acme doesn't qualify)
    assert name != "bse"


def test_extract_company_name_returns_none_when_no_candidates() -> None:
    """Empty / unrecognizable pages → no company found, user must enter."""
    from ingestion.metadata_extractor import extract_company_name

    name, confidence, method = extract_company_name(["", "lowercase only text here"])
    assert name is None
    assert confidence == 0.0
    assert method == "none"


def test_normalize_company_name() -> None:
    from ingestion.metadata_extractor import normalize_company_name

    assert normalize_company_name("Infosys Limited") == "infosys"
    assert normalize_company_name("HDFC Bank Ltd.") == "hdfc bank"
    assert normalize_company_name("Tata Consultancy Services Limited") == "tata consultancy services"
    assert normalize_company_name("  Acme Corp.  ") == "acme"  # " Corp." is a legal suffix


# ---------------------------------------------------------------------------
# Story 3.6 — Year extraction (all 6 strategies)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected_year,expected_method", [
    ("FY: 2024 financial highlights", 2024, "explicit_fy"),
    ("April 2023 to March 2024 performance", 2024, "date_range"),
    ("for the year ended March 31, 2024", 2024, "year_ended"),
    ("Annual Report 2023-24 overview", 2024, "annual_report_range"),
    ("Period 2022-23 results", 2023, "standalone_range"),
    ("Annual Report: 2024 key milestones", 2024, "annual_report_year"),
])
def test_extract_year_strategies(text: str, expected_year: int, expected_method: str) -> None:
    from ingestion.metadata_extractor import extract_year

    year, confidence, method = extract_year(text)
    assert year == expected_year, f"Expected {expected_year}, got {year} via {method}"
    assert confidence > 0
    assert method == expected_method


def test_extract_year_returns_none_when_absent() -> None:
    from ingestion.metadata_extractor import extract_year

    year, confidence, method = extract_year("No date information here.")
    assert year is None
    assert confidence == 0.0
    assert method == "none"


# ---------------------------------------------------------------------------
# Story 3.7 — Report type detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected_type", [
    ("Annual Report directors' report annual general meeting", "annual_report"),
    ("Investor Presentation investor deck Q3 earnings", "investor_presentation"),
    ("Sustainability Report ESG report environmental social governance", "sustainability_report"),
    ("Quarterly Report Q2 results quarterly results", "quarterly_report"),
    ("no signals here", "annual_report"),  # safe default
])
def test_detect_report_type(text: str, expected_type: str) -> None:
    from ingestion.metadata_extractor import detect_report_type

    assert detect_report_type(text) == expected_type


# ---------------------------------------------------------------------------
# Story 3.8 — Top-level extract_metadata returns DocumentMetadata
# ---------------------------------------------------------------------------

def test_extract_metadata_e2e(clean_report_pdf: Path) -> None:
    from ingestion.metadata_extractor import extract_metadata, DocumentMetadata

    meta = extract_metadata(str(clean_report_pdf))

    assert isinstance(meta, DocumentMetadata)
    assert meta.source_file != ""
    assert meta.report_type in ("annual_report", "investor_presentation",
                                 "sustainability_report", "quarterly_report")
    assert isinstance(meta.confidence, dict)
    assert isinstance(meta.extraction_method, dict)

    # clean_report_pdf has "Annual Report 2024" on page 1 → year should be 2024
    assert meta.year == 2024, f"Expected year=2024, got {meta.year}"


# ---------------------------------------------------------------------------
# Story 3.9 — DocumentRegistry
# ---------------------------------------------------------------------------

def test_registry_register_and_query() -> None:
    from ingestion.metadata_extractor import DocumentRegistry

    reg = DocumentRegistry()
    reg.register({"company": "foo", "year": 2023, "source_file": "foo_2023.pdf"})
    reg.register({"company": "bar", "year": 2024, "source_file": "bar_2024.pdf"})

    assert set(reg.get_companies()) == {"foo", "bar"}
    assert set(reg.get_years()) == {2023, 2024}
    pairs = reg.get_company_year_pairs()
    assert ("foo", 2023) in pairs
    assert ("bar", 2024) in pairs
    assert len(reg.get_all_metadata()) == 2


def test_registry_deduplicates_by_source_file() -> None:
    from ingestion.metadata_extractor import DocumentRegistry

    reg = DocumentRegistry()
    reg.register({"company": "foo", "year": 2023, "source_file": "foo.pdf"})
    reg.register({"company": "foo_updated", "year": 2023, "source_file": "foo.pdf"})

    # Second registration should overwrite the first (same source_file key).
    assert len(reg.get_all_metadata()) == 1
    assert reg.get_companies() == ["foo_updated"]
