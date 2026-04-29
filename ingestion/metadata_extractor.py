"""Layer-1 metadata extraction: company name, year, report type.

Fully generic — no hardcoded company names. Discovers metadata from
PDF content using structural patterns common to all annual reports.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from config.settings import METADATA_SCAN_PAGES
from config.section_taxonomy import REPORT_TYPES


@dataclass
class DocumentMetadata:
    company: str | None
    year: int | None
    report_type: str
    source_file: str
    confidence: dict[str, float] = field(default_factory=dict)
    extraction_method: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_metadata(
    pdf_path: str | Path,
    display_name: str | None = None,
) -> DocumentMetadata:
    """Extract company, year, report_type from the first few pages of a PDF."""
    pdf_path = Path(pdf_path)
    pages = _read_first_pages_as_list(pdf_path, METADATA_SCAN_PAGES)
    pdf_meta = _read_pdf_metadata(pdf_path)
    pages_text = "\n".join(pages)
    source_name = display_name or pdf_path.name

    company, co_conf, co_method = extract_company_name(
        pages, pdf_meta=pdf_meta, filename=source_name,
    )
    year, yr_conf, yr_method = extract_year(pages_text)
    report_type = detect_report_type(pages_text)

    return DocumentMetadata(
        company=company,
        year=year,
        report_type=report_type,
        source_file=source_name,
        confidence={"company": co_conf, "year": yr_conf},
        extraction_method={"company": co_method, "year": yr_method},
    )


# ---------------------------------------------------------------------------
# Company name strategies
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(
    r"^\d{1,2}[\s/\-]\w+[\s/\-]\d{2,4}$|"      # 07 August 2025
    r"^\w+\s+\d{1,2},?\s+\d{4}$|"               # August 07, 2025
    r"^\d{4}$|"                                   # bare year
    r"^(january|february|march|april|may|june|july|august|september|"
    r"october|november|december)",
    re.IGNORECASE,
)

# Short acronyms and non-company tokens often appear large on cover pages
_NON_COMPANY_TOKENS = frozenset([
    "bse", "nse", "mcx", "sebi", "rbi", "cin", "isin",
    "limited", "ltd", "annual", "report", "annual report",
    "notice", "agm", "egm", "ipo", "nifty", "sensex",
    "india", "bharat", "corporate", "registered",
])


def extract_from_font_size(pdf_path: str) -> str | None:
    """Strategy 1 (HIGH): largest-font text on pages 0–1 is usually the company name."""
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return None

    with doc:
        for page_num in range(min(2, len(doc))):
            page = doc[page_num]
            blocks = page.get_text("dict")["blocks"]
            spans: list[tuple[str, float]] = []
            for block in blocks:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        text = span["text"].strip()
                        size = span["size"]
                        if (len(text) > 2
                                and not text.replace(" ", "").isdigit()
                                and not _DATE_RE.match(text)
                                and not _ADDRESS_SIGNALS.search(text)
                                and text.lower() not in _NON_COMPANY_TOKENS):
                            spans.append((text, size))
            if spans:
                spans.sort(key=lambda x: x[1], reverse=True)
                return spans[0][0]
    return None


_ADDRESS_SIGNALS = re.compile(
    r"floor|building|tower|plot|sector|phase|road|street|nagar|"
    r"tel:|fax:|phone|email|@|www\.|\.com|pin\s*:|pincode|"
    r"registered\s*(office|address)|corporate\s*office|"
    r"\d{5,}",  # long digit string = pin code / phone
    re.IGNORECASE,
)

_LEGAL_ENTITY_PATTERNS = [
    # Greedy capture — picks up multi-word names like "Zephyr Bank" before "Limited"
    r"([A-Z][A-Za-z\s&.\'-]{2,50})\s+(?:Limited|Ltd\.?)\b",
    r"([A-Z][A-Za-z\s&.\'-]{2,50})\s+(?:Corporation|Corp\.?|Inc\.?|PLC|plc)\b",
]
_LEGAL_FALSE_POSITIVES = frozenset(
    [
        "The Company", "Reserve Bank", "Securities Exchange",
        "Stock Exchange", "Companies Act",
    ]
)

# Normalized names that are never the subject company
_NORMALIZED_FALSE_POSITIVES = frozenset([
    # Indian regulators / exchanges
    "bse", "nse", "sebi", "rbi", "mcx", "nsdl", "cdsl",
    "national stock exchange", "national stock exchange of india",
    "bombay stock exchange",
    "securities and exchange board", "securities and exchange board of india",
    "reserve bank", "reserve bank of india",
    "ministry of corporate affairs", "registrar of companies",
    # Generic doc-title noise
    "annual report", "integrated annual report",
    "investor presentation", "earnings call", "conference call",
    "quarterly results", "directors report", "auditors report",
    "notice", "agm", "egm", "ipo",
    "table of contents", "forward looking", "safe harbor",
    # Calendar
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    # Decorative logo fragments seen on real reports
    "samridh", "rodhe",
])

# Capitalized name patterns:
#   _MULTI_WORD_RE  — 2 or 3 capitalized words (e.g. "Tata Consultancy Services").
#                     Capped at 3 to avoid 4+-word person names like
#                     "Suryanarayana Anur Gurugopala Raju Manikantha".
#   _SINGLE_WORD_RE — single capitalized word ≥4 chars (e.g. "Infosys").
#   _ALL_CAPS_RE    — 2-5-char all-caps acronym (e.g. "TCS", "HDFC").
_MULTI_WORD_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b")
_SINGLE_WORD_RE = re.compile(r"\b[A-Z][a-z]{3,}\b")
_ALL_CAPS_RE = re.compile(r"\b[A-Z]{2,5}\b")

# Common English / document-structure words that capitalize at sentence start.
# These would otherwise pollute the single-word candidate list.
_ENGLISH_STOPWORDS = frozenset([
    "the", "and", "for", "with", "this", "that", "these", "those",
    "from", "into", "such", "their", "your", "have", "been", "were",
    "will", "would", "could", "should", "shall", "must",
    "annual", "report", "company", "year", "ended", "ending",
    "directors", "board", "shareholders", "members", "report",
    "notice", "meeting", "general", "auditors", "auditor", "secretary",
    "managing", "chairman", "chief", "executive", "officer",
    "limited", "private", "public", "regulations", "regulation",
    "schedule", "summary", "introduction", "contents", "overview",
    "performance", "highlights", "results", "earnings", "revenue",
    "operations", "business", "industry", "global", "indian",
    "during", "under", "above", "below", "between", "across",
    "about", "before", "after", "while", "within",
    "empowering", "shaping", "building", "leading", "growing",
    "transformation", "innovation", "technology", "digital",
])


def extract_from_frequency(
    pages: list[str],
    pdf_meta: dict | None = None,
    filename: str | None = None,
) -> str | None:
    """Pick the most frequently mentioned company-name candidate.

    Sources of candidates, all feeding the same frequency counter:
      • PDF document metadata (title/subject/author) — publisher-set, weight ×50
      • Filename (sans extension/year/AR suffix) — user-named, weight ×30
      • Pages 1..N text — page 1 = 5×, page 2 = 2×, page 3 = 1×

    Filters: known false positives (BSE/NSE/RBI/regulators), generic English
    stopwords, anything <4 chars after normalization, anything that looks
    like a 4+-word person name.
    """
    counter: dict[str, float] = {}

    # ----- Source 1: PDF document metadata (very high signal) -----
    if pdf_meta:
        for key in ("title", "subject", "author"):
            val = (pdf_meta.get(key) or "").strip()
            if val:
                _add_candidates(val, weight=50, counter=counter)

    # ----- Source 2: filename hint -----
    if filename:
        # Strip extension and known suffix patterns before extracting candidates.
        name = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
        for pattern in [
            r"[\s_\-]annual[\s_\-]report.*",
            r"[\s_\-]ar\b.*",
            r"[\s_\-]fy[\s_\-]?\d.*",
            r"[\s_\-]q[1-4].*",
            r"\d{2,4}[\-\/_]?\d{0,4}",
        ]:
            name = re.sub(pattern, "", name, flags=re.IGNORECASE)
        cleaned = name.replace("_", " ").replace("-", " ").strip()
        if cleaned:
            _add_candidates(cleaned.title(), weight=30, counter=counter)

    # ----- Source 3: per-page text with strong page-1 weighting -----
    page_weights = [5, 2, 1, 1, 1]
    for page_idx, page_text in enumerate(pages):
        if not page_text:
            continue
        weight = page_weights[page_idx] if page_idx < len(page_weights) else 1
        _add_candidates(page_text, weight=weight, counter=counter)

    if not counter:
        return None

    # Highest weighted count wins; ties broken by longer (more specific) name.
    return max(counter.keys(), key=lambda n: (counter[n], len(n)))


def _add_candidates(text: str, weight: float, counter: dict[str, float]) -> None:
    """Extract candidate company names from *text* and accumulate into *counter*."""
    candidates: list[str] = []
    candidates += _MULTI_WORD_RE.findall(text)
    candidates += _SINGLE_WORD_RE.findall(text)
    candidates += _ALL_CAPS_RE.findall(text)

    for cand in candidates:
        normalized = normalize_company_name(cand)
        if not _is_valid_candidate(normalized):
            continue
        counter[normalized] = counter.get(normalized, 0) + weight


def _is_valid_candidate(normalized: str) -> bool:
    if not normalized or len(normalized) < 3:
        return False
    if normalized in _NORMALIZED_FALSE_POSITIVES:
        return False
    if normalized in _ENGLISH_STOPWORDS:
        return False
    # Drop multi-word phrases of 4+ words (likely person full names).
    if normalized.count(" ") >= 3:
        return False
    return True


def extract_from_legal_entity(pages_text: str) -> str | None:
    """Strategy 2 (HIGH): 'XYZ Limited / Ltd. / Corporation / Inc.' pattern."""
    for pattern in _LEGAL_ENTITY_PATTERNS:
        matches = re.findall(pattern, pages_text)
        if matches:
            cleaned = [
                m.strip()
                for m in matches
                if (m.strip() not in _LEGAL_FALSE_POSITIVES
                    and len(m.strip()) > 3
                    and not _ADDRESS_SIGNALS.search(m))
            ]
            if cleaned:
                return cleaned[0]
    return None


_COMPANY_NAME_RE = re.compile(
    r"^[A-Z][A-Za-z0-9\s&.\'\-]{2,60}$"  # starts uppercase, reasonable length
)
_BODY_TEXT_SIGNALS = re.compile(
    r"\bof\s+the\b|\bin\s+the\b|\bfor\s+the\b|\bpursuant\b|\bregulation\b|"
    r"\bsection\b|\bschedule\b|\bhereby\b|\bwhereas\b|\bshall\b",
    re.IGNORECASE,
)


def extract_from_cin(pages_text: str) -> str | None:
    """Strategy 3 (VERY HIGH for Indian reports): company name adjacent to CIN line."""
    lines = pages_text.split("\n")
    for i, line in enumerate(lines):
        if re.search(r"CIN\s*[:]\s*[A-Z]\d+[A-Z]+\d+", line, re.IGNORECASE):
            # Walk backwards — find the nearest line that looks like a company name
            for j in range(i - 1, max(i - 8, -1), -1):
                candidate = lines[j].strip()
                if (len(candidate) > 3
                        and not candidate.isdigit()
                        and _COMPANY_NAME_RE.match(candidate)
                        and not _ADDRESS_SIGNALS.search(candidate)
                        and not _BODY_TEXT_SIGNALS.search(candidate)
                        and len(candidate.split()) <= 8):  # company names ≤ 8 words
                    return candidate
            # Fallback: text on same line before "CIN"
            cin_match = re.match(r"(.+?)\s*CIN", line)
            if cin_match:
                candidate = cin_match.group(1).strip()
                if (len(candidate) > 3
                        and not _ADDRESS_SIGNALS.search(candidate)
                        and not _BODY_TEXT_SIGNALS.search(candidate)):
                    return candidate
    return None


def extract_from_filename(filename: str) -> str | None:
    """Strategy 4 (LOW – last resort): parse company name from filename."""
    name = os.path.splitext(filename)[0]
    # Strip common report suffixes (underscores or spaces)
    for suffix in [
        r"[\s_\-]annual[\s_\-]report", r"[\s_\-]ar\b", r"[\s_\-]fy[\s_\-]?\d",
        r"[\s_\-]annualreport",
    ]:
        name = re.sub(suffix + r".*", "", name, flags=re.IGNORECASE)
    # Strip year patterns: 2024, 24-25, FY24, FY2024
    name = re.sub(r"[\s_\-]?(?:FY)?[\s_\-]?\d{2,4}[\-\/]?\d{0,4}", "", name, flags=re.IGNORECASE)
    name = name.replace("_", " ").replace("-", " ").strip()
    return name if len(name) > 1 else None


def extract_company_name(
    pages: list[str],
    pdf_meta: dict | None = None,
    filename: str | None = None,
) -> tuple[str | None, float, str]:
    """Frequency-based company-name detection.

    Aggregates candidates from PDF document metadata, the upload filename,
    and the first few pages of rendered text into a single frequency counter.
    Returns the most-mentioned candidate after dropping known false positives
    (regulators / exchanges / English stopwords / 4+-word person names).
    The user-confirmation panel in the sidebar is the safety net when this
    misses.
    """
    result = extract_from_frequency(pages, pdf_meta=pdf_meta, filename=filename)
    if not result:
        return (None, 0.0, "none")

    normalized = normalize_company_name(result)
    if not normalized:
        return (None, 0.0, "none")
    if normalized in _NORMALIZED_FALSE_POSITIVES:
        return (None, 0.0, "none")
    if len(normalized) <= 3:
        return (None, 0.0, "none")

    return (normalized, 0.85, "frequency")


def normalize_company_name(raw_name: str) -> str:
    """Strip legal suffixes and lowercase for consistent metadata keys."""
    name = raw_name.strip()
    for suffix in (
        " Limited", " Ltd.", " Ltd", " Corporation", " Corp.",
        " Inc.", " PLC", " plc", " LLP",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    name = name.strip().lower()
    # Strip again in case the input was already lowercase (frequency strategy
    # normalizes during scoring, then the caller may normalize again).
    for suffix in (
        " limited", " ltd.", " ltd", " corporation", " corp.",
        " inc.", " plc", " llp",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip()


# ---------------------------------------------------------------------------
# Year extraction
# ---------------------------------------------------------------------------

def extract_year(pages_text: str) -> tuple[int | None, float, str]:
    """Return (year, confidence, method). Tries 6 strategies in priority order."""

    # Strategy 1: explicit FY
    m = re.search(r"(?:FY|Fiscal\s+Year)\s*[:\-]?\s*(\d{4})", pages_text, re.IGNORECASE)
    if m:
        return (int(m.group(1)), 0.95, "explicit_fy")

    # Strategy 2: "April 2023 to March 2024"
    m = re.search(
        r"(?:April|March|January)\s+\d{4}\s+(?:to|-)\s+(?:March|December|April)\s+(\d{4})",
        pages_text, re.IGNORECASE,
    )
    if m:
        return (int(m.group(1)), 0.95, "date_range")

    # Strategy 3: "year ended March 31, 2024"
    m = re.search(
        r"year\s+ended?\s+(?:March|December)\s+\d{1,2},?\s+(\d{4})",
        pages_text, re.IGNORECASE,
    )
    if m:
        return (int(m.group(1)), 0.95, "year_ended")

    # Strategy 4: "Annual Report 2023-24"
    m = re.search(
        r"Annual\s+Report\s*[:\-]?\s*(\d{4})\s*[-–]\s*(\d{2,4})",
        pages_text, re.IGNORECASE,
    )
    if m:
        start_year = int(m.group(1))
        end_part = m.group(2)
        end_year = int(str(start_year)[:2] + end_part) if len(end_part) == 2 else int(end_part)
        return (end_year, 0.85, "annual_report_range")

    # Strategy 5: standalone range "2023-24"
    m = re.search(r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\b", pages_text)
    if m:
        start_year = int(m.group(1))
        end_part = m.group(2)
        end_year = int(str(start_year)[:2] + end_part) if len(end_part) == 2 else int(end_part)
        return (end_year, 0.70, "standalone_range")

    # Strategy 6: "Annual Report: 2024"
    m = re.search(
        r"Annual\s+Report\s*[:\-]?\s*(20\d{2})\b", pages_text, re.IGNORECASE
    )
    if m:
        return (int(m.group(1)), 0.60, "annual_report_year")

    return (None, 0.0, "none")


# ---------------------------------------------------------------------------
# Report type detection
# ---------------------------------------------------------------------------

_REPORT_SIGNALS: dict[str, list[str]] = {
    "annual_report": [
        "annual report", "integrated annual report",
        "annual general meeting", "directors' report",
        "director's report", "directors report",
    ],
    "investor_presentation": [
        "investor presentation", "investor deck",
        "earnings presentation", "quarterly presentation",
    ],
    "sustainability_report": [
        "sustainability report", "esg report",
        "environmental social governance",
    ],
    "quarterly_report": [
        "quarterly results", "quarterly report",
        "q1 results", "q2 results", "q3 results", "q4 results",
    ],
}


def detect_report_type(pages_text: str) -> str:
    """Return the most likely report type from first-page text signals."""
    text_lower = pages_text.lower()
    scores = {
        rt: sum(1 for s in signals if s in text_lower)
        for rt, signals in _REPORT_SIGNALS.items()
    }
    if not any(scores.values()):
        return "annual_report"
    return max(scores, key=scores.get)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Document registry
# ---------------------------------------------------------------------------

class DocumentRegistry:
    """Tracks all ingested documents and their confirmed metadata.

    Used by query enhancer, guardrails, and router so they know dynamically
    which companies and years are available — no hardcoding anywhere.
    """

    def __init__(self) -> None:
        self._docs: dict[str, dict] = {}  # source_file → metadata

    def register(self, metadata: dict) -> None:
        self._docs[metadata["source_file"]] = metadata

    def get_companies(self) -> list[str]:
        return list({d["company"] for d in self._docs.values() if d.get("company")})

    def get_years(self) -> list[int]:
        return list({d["year"] for d in self._docs.values() if d.get("year")})

    def get_company_year_pairs(self) -> list[tuple[str, int]]:
        return [
            (d["company"], d["year"])
            for d in self._docs.values()
            if d.get("company") and d.get("year")
        ]

    def get_report_type(self, company: str, year: int) -> str | None:
        """Return the report_type for a (company, year) pair, or None if not found."""
        for d in self._docs.values():
            if d.get("company") == company and d.get("year") == year:
                return d.get("report_type")
        return None

    def get_all_metadata(self) -> list[dict]:
        return list(self._docs.values())

    def is_empty(self) -> bool:
        return len(self._docs) == 0


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _read_first_pages(pdf_path: Path, n: int) -> str:
    return "\n".join(_read_first_pages_as_list(pdf_path, n))


def _read_first_pages_as_list(pdf_path: Path, n: int) -> list[str]:
    """Return per-page text for the first *n* pages (page-aware metadata)."""
    texts: list[str] = []
    try:
        with fitz.open(str(pdf_path)) as doc:
            for page in doc[: min(n, len(doc))]:
                texts.append(page.get_text())
    except Exception:
        pass
    return texts


def _read_pdf_metadata(pdf_path: Path) -> dict:
    """Return the PDF's document metadata dict (title/author/subject/etc.)."""
    try:
        with fitz.open(str(pdf_path)) as doc:
            return dict(doc.metadata or {})
    except Exception:
        return {}
