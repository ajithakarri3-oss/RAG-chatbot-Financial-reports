"""Pytest configuration: sys.path setup + shared PDF fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# PDF fixture helpers (Epic 2)
# ---------------------------------------------------------------------------

def _make_clean_report(out: Path) -> Path:
    """5-page PDF: cover with large-font company name + 4 body pages."""
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import A4

    c = rl_canvas.Canvas(str(out), pagesize=A4)
    w, h = A4

    # Page 1 — cover
    c.setFont("Helvetica-Bold", 28)
    c.drawString(72, h - 100, "ACME Corp")
    c.setFont("Helvetica", 12)
    c.drawString(72, h - 130, "Annual Report 2024")
    c.drawString(72, h - 150, "Building a better tomorrow.")
    c.showPage()

    # Pages 2-5 — body text
    for page_num in range(2, 6):
        c.setFont("Helvetica", 12)
        c.drawString(72, h - 72, f"Page {page_num} of the report.")
        c.drawString(72, h - 90, "This section discusses operational highlights.")
        c.showPage()

    c.save()
    return out


def _make_table_pdf(out: Path) -> Path:
    """1-page PDF with a bordered 3×3 table that pdfplumber can detect."""
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4

    doc = SimpleDocTemplate(str(out), pagesize=A4)
    data = [
        ["Product", "Units", "Revenue"],
        ["Widget A", "1000", "50000"],
        ["Widget B", "2000", "80000"],
    ]
    table = Table(data, colWidths=[150, 100, 100])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )
    doc.build([table])
    return out


def _make_header_footer_pdf(out: Path) -> Path:
    """5-page PDF where every page has the same header line (to be stripped)."""
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import A4

    c = rl_canvas.Canvas(str(out), pagesize=A4)
    w, h = A4
    header = "ACME CORP — ANNUAL REPORT 2024"

    body_lines = [
        "The company expanded its operations into three new markets this year.",
        "Total headcount increased by 12 percent compared to the previous period.",
        "Capital expenditure was allocated primarily toward digital infrastructure.",
        "Customer satisfaction scores improved across all product segments.",
        "The board approved a final dividend of five rupees per share.",
    ]
    for i in range(1, 6):
        c.setFont("Helvetica", 10)
        c.drawString(72, h - 40, header)
        c.setFont("Helvetica", 12)
        c.drawString(72, h - 80, f"Page {i} — Section overview for the fiscal year.")
        c.drawString(72, h - 100, body_lines[i - 1])
        c.showPage()

    c.save()
    return out


def _make_scanned_pdf(out: Path) -> Path:
    """1-page PDF with barely any text (simulates a scanned/image page)."""
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import A4

    c = rl_canvas.Canvas(str(out), pagesize=A4)
    _, h = A4
    # Only a few characters — well below the 50-char threshold
    c.setFont("Helvetica", 12)
    c.drawString(72, h - 100, "Hi.")
    c.showPage()
    c.save()
    return out


# ---------------------------------------------------------------------------
# Session-scoped fixtures (built once per test session)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def clean_report_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_clean_report(tmp_path_factory.mktemp("pdfs") / "clean_report.pdf")


@pytest.fixture(scope="session")
def table_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_table_pdf(tmp_path_factory.mktemp("pdfs") / "table_report.pdf")


@pytest.fixture(scope="session")
def header_footer_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_header_footer_pdf(tmp_path_factory.mktemp("pdfs") / "header_footer.pdf")


@pytest.fixture(scope="session")
def scanned_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_scanned_pdf(tmp_path_factory.mktemp("pdfs") / "scanned.pdf")
