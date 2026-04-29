# PRD: Annual Report RAG Pipeline (v2)

## 1. Project Summary

A functional Q&A chatbot that ingests 4–5 annual report PDFs, chunks and embeds them with rich metadata, and answers natural language questions with grounded, cited responses. Built as an AI Engineer Intern assignment — not production-grade, but architecturally sound with thoughtful extras.

**Scope boundary:** Single-user, local-first, demo-ready. No auth, no multi-tenancy, no cloud deployment.

**Core design principle:** The system must work with ANY annual report PDF the user uploads. No hardcoded company names, no pre-defined document sets. The metadata extraction pipeline is fully generic.

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     INGESTION PIPELINE                       │
│                                                              │
│  PDF Upload (4–5 annual reports)                             │
│       │                                                      │
│       ├─ Text Extraction ──────── PyMuPDF (fitz)             │
│       ├─ Table Extraction ─────── pdfplumber                 │
│       │                                                      │
│       ├─ Layer 1: Hard Metadata (auto-extract + user confirm)│
│       │   ┌──────────────────────────────────────────┐       │
│       │   │ Auto-detect company, year, report_type   │       │
│       │   │ from first 3 pages using multi-strategy  │       │
│       │   │ extraction (font size, CIN, legal entity,│       │
│       │   │ fiscal year patterns). NO hardcoded names│       │
│       │   │                                          │       │
│       │   │ Show detected metadata to user in UI     │       │
│       │   │ User confirms, corrects, or fills gaps   │       │
│       │   │ Confirmed metadata becomes ground truth  │       │
│       │   └──────────────────────────────────────────┘       │
│       │                                                      │
│       ├─ Layer 2: Structural Metadata                        │
│       │   (section detection via TOC parsing + keyword rules)│
│       │                                                      │
│       ├─ Section-Aware Chunking (~500 tokens, 50 overlap)    │
│       │                                                      │
│       ├─ Embed Chunks ─────────── sentence-transformers      │
│       │                                                      │
│       └─ Store ────────────────── ChromaDB                   │
│           (text + vector + confirmed metadata per chunk)     │
│                                                              │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                      QUERY PIPELINE                          │
│                                                              │
│  User Question                                               │
│       │                                                      │
│       ├─ 1. Input Guardrail                                  │
│       │      Is this about the uploaded reports?             │
│       │      (uses ingested company list dynamically)        │
│       │                                                      │
│       ├─ 2. Query Enhancer                                   │
│       │      Resolve references from history                 │
│       │      Classify: simple / medium / complex             │
│       │      Rewrite or decompose into sub-queries           │
│       │      Extract target metadata per sub-query           │
│       │      (matches against ingested companies/years)      │
│       │                                                      │
│       ├─ 3. Query Router                                     │
│       │      "retrieve" or "conversational"                  │
│       │                                                      │
│       ├─ 4a. If CONVERSATIONAL:                              │
│       │       LLM answers from history directly              │
│       │                                                      │
│       ├─ 4b. If RETRIEVE (per sub-query):                    │
│       │       Pre-filter chunks by metadata                  │
│       │       Vector similarity search (top 5 per sub-query) │
│       │       Expand to neighbor chunks (sliding window ±1)  │
│       │                                                      │
│       ├─ 5. Merge + deduplicate chunks from all sub-queries  │
│       │                                                      │
│       ├─ 6. LLM Answer Generation                            │
│       │      (chunks + conversation history + question)      │
│       │                                                      │
│       ├─ 7. Output Guardrail (LLM-as-Judge)                  │
│       │      Grounded? Hallucinated? Relevant?               │
│       │                                                      │
│       ├─ 8. Store turn in conversation history               │
│       │                                                      │
│       └─ 9. Display: answer + quality badge + audit trail    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Tech Stack

| Component          | Tool                                      | Why                                              |
|--------------------|-------------------------------------------|--------------------------------------------------|
| PDF text parsing   | PyMuPDF (fitz)                            | Fast, reliable for prose extraction               |
| PDF table parsing  | pdfplumber                                | Best table boundary detection for PDFs            |
| Embeddings         | sentence-transformers (all-MiniLM-L6-v2)  | Light, fast, good enough for this scale           |
| Vector store       | ChromaDB                                  | Local, no infra, built-in metadata filtering      |
| LLM                | Gemma 2 9B or Qwen 2.5 7B via Ollama     | Local, free, good instruction-following           |
| UI                 | Streamlit                                 | Fastest path to a working demo                    |
| Language           | Python                                    |                                                   |

**No LangChain/LlamaIndex for core pipeline logic.** Use individual libraries and wire them yourself. You need to explain every decision in the live demo.

---

## 4. Project Structure

```
annual-report-rag/
├── app.py                      # Streamlit entry point
├── requirements.txt
├── .env                        # NEVER commit — API keys if any
├── .gitignore
│
├── config/
│   ├── settings.py             # All constants, model names, chunk sizes
│   └── section_taxonomy.py     # Section enum + keyword mappings
│
├── ingestion/
│   ├── pdf_parser.py           # Text + table extraction from PDFs
│   ├── metadata_extractor.py   # Layer 1: generic hard metadata extraction
│   ├── section_detector.py     # Layer 2: TOC parsing + section tagging
│   ├── chunker.py              # Section-aware chunking logic
│   └── pipeline.py             # Orchestrates full ingestion flow
│
├── retrieval/
│   ├── vector_store.py         # ChromaDB wrapper (store, query, filter)
│   ├── query_enhancer.py       # Reference resolution + decomposition
│   ├── query_router.py         # Retrieve vs conversational decision
│   └── retriever.py            # Filter → search → expand neighbors
│
├── generation/
│   ├── llm_client.py           # Ollama wrapper for all LLM calls
│   ├── prompt_templates.py     # All prompts in one place
│   ├── generator.py            # Answer generation with citations
│   └── guardrails.py           # Input guardrail + LLM-as-judge
│
├── memory/
│   └── conversation.py         # Conversation history manager
│
├── data/
│   ├── pdfs/                   # Input PDFs (gitignored)
│   └── chroma_db/              # ChromaDB persistent store (gitignored)
│
├── tests/
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_guardrails.py
│
├── scripts/
│   └── ingest.py               # CLI script to run ingestion independently
│
└── docs/
    └── architecture.md         # Writeup of design decisions
```

---

## 5. Component Specifications

### 5.1 PDF Parsing (`ingestion/pdf_parser.py`)

**Inputs:** PDF file path
**Outputs:** List of `PageContent` objects

```python
@dataclass
class PageContent:
    page_number: int
    text: str                    # prose content from PyMuPDF
    tables: list[str]            # each table as markdown string
    source_file: str
```

**Logic:**
- Use PyMuPDF (`fitz`) for text extraction per page
- Use pdfplumber for table detection per page
- If a page has detected tables, extract each table as a markdown-formatted string
- Store tables as separate entries tagged with `chunk_type: "table"`
- Strip headers/footers if repeated across pages (simple heuristic: if the same line appears on >80% of pages, it's a header/footer)

**Edge cases:**
- Scanned PDFs: detect if a page yields <50 chars of text, log a warning, skip it
- Pages with both prose and tables: extract both, store separately

---

### 5.2 Hard Metadata Extraction (`ingestion/metadata_extractor.py`)

**Layer 1 — Document-level metadata. Fully generic, no hardcoded company names.**

**Inputs:** PDF file path + extracted page content from first 3 pages
**Outputs:** `DocumentMetadata` with confidence scores

```python
@dataclass
class DocumentMetadata:
    company: str | None       # auto-detected, None if uncertain
    year: int | None          # auto-detected, None if uncertain
    report_type: str          # auto-detected, defaults to "annual_report"
    source_file: str          # original filename
    confidence: dict          # per-field confidence: {"company": 0.9, "year": 0.95}
    extraction_method: dict   # how each field was found, for audit trail
```

**Design principle:** The system does NOT know which companies exist. It discovers
the company name from the PDF content itself using structural patterns that are
common across ALL annual reports (legal entity names, CIN numbers, title page
formatting). After auto-extraction, the user confirms or corrects the detected values.

#### 5.2.1 Company Name Extraction

**Multi-strategy approach — try each, take highest confidence match:**

**Strategy 1: Largest font text on page 1 (confidence: HIGH)**
The cover page of virtually every annual report has the company name in the largest
font. PyMuPDF exposes font size per text span.
```python
def extract_from_font_size(pdf_path: str) -> str | None:
    """
    Extract text rendered in the largest font on pages 0-1.
    Filter out very short strings (<3 chars) and numbers-only strings.
    The remaining largest-font text is almost always the company name.
    """
    doc = fitz.open(pdf_path)
    for page_num in [0, 1]:
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        # Collect all text spans with their font sizes
        spans = []
        for block in blocks:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    text = span["text"].strip()
                    size = span["size"]
                    if len(text) > 2 and not text.replace(" ", "").isdigit():
                        spans.append((text, size))
        if spans:
            # Sort by font size descending
            spans.sort(key=lambda x: x[1], reverse=True)
            largest = spans[0][0]
            # Clean up: remove trailing "Limited", "Ltd." etc for normalization
            return largest
    return None
```

**Strategy 2: Legal entity pattern (confidence: HIGH)**
Almost every annual report contains "{Company Name} Limited" or "{Company Name} Ltd."
within the first 3 pages. This is a legal requirement for Indian companies.
```python
def extract_from_legal_entity(pages_text: str) -> str | None:
    """
    Find patterns like 'XYZ Limited', 'XYZ Ltd.', 'XYZ Corporation',
    'XYZ Inc.' in the first 3 pages. Works for any company, any country.
    """
    patterns = [
        # Indian companies
        r"([A-Z][A-Za-z\s&.'-]{2,50})\s+(?:Limited|Ltd\.?)\b",
        # US/international companies
        r"([A-Z][A-Za-z\s&.'-]{2,50})\s+(?:Corporation|Corp\.?|Inc\.?|PLC|plc)\b",
        # Banks
        r"([A-Z][A-Za-z\s&.'-]{2,50})\s+(?:Bank|Financial Services)\s+(?:Limited|Ltd\.?)\b",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, pages_text)
        if matches:
            # Take the first match (usually the most prominent)
            # Filter out common false positives
            false_positives = ["The Company", "Reserve Bank", "Securities Exchange",
                                "Stock Exchange", "Companies Act"]
            cleaned = [m.strip() for m in matches
                       if m.strip() not in false_positives and len(m.strip()) > 3]
            if cleaned:
                return cleaned[0]
    return None
```

**Strategy 3: CIN (Corporate Identity Number) line (confidence: VERY HIGH for Indian reports)**
Every Indian company's annual report contains a CIN on page 1 or 2. The company
name is always adjacent to it.
```python
def extract_from_cin(pages_text: str) -> str | None:
    """
    CIN line format: 'CIN: L85110KA1981PLC013115'
    Company name is typically on the same line, the line above, or the line below.
    """
    lines = pages_text.split('\n')
    for i, line in enumerate(lines):
        if re.search(r'CIN\s*[:]\s*[A-Z]\d+[A-Z]+\d+', line, re.IGNORECASE):
            # Check line above for company name
            if i > 0:
                above = lines[i-1].strip()
                if len(above) > 3 and not above.isdigit():
                    return above
            # Check same line (CIN might be after company name)
            cin_match = re.match(r'(.+?)\s*CIN', line)
            if cin_match and len(cin_match.group(1).strip()) > 3:
                return cin_match.group(1).strip()
    return None
```

**Strategy 4: Filename parsing (confidence: LOW — last resort)**
```python
def extract_from_filename(filename: str) -> str | None:
    """
    Try to parse company name from filename.
    'infosys_annual_report_2024.pdf' → 'infosys'
    'TCS_AR_2024.pdf' → 'TCS'
    """
    name = os.path.splitext(filename)[0]
    # Remove common suffixes
    for suffix in ["_annual_report", "_ar", "_annualreport", "_AR"]:
        name = re.sub(suffix + r'.*', '', name, flags=re.IGNORECASE)
    # Remove year patterns
    name = re.sub(r'[_\-]?\d{4}[_\-]?\d{0,4}', '', name)
    # Clean up
    name = name.replace('_', ' ').replace('-', ' ').strip()
    return name if len(name) > 1 else None
```

**Orchestration — combine strategies:**
```python
def extract_company_name(pdf_path: str, pages_text: str) -> tuple[str | None, float, str]:
    """
    Returns: (company_name, confidence, extraction_method)
    """
    # Try strategies in order of reliability
    strategies = [
        ("cin_line",     extract_from_cin,          0.95),
        ("font_size",    extract_from_font_size,    0.85),
        ("legal_entity", extract_from_legal_entity, 0.80),
        ("filename",     extract_from_filename,     0.40),
    ]

    for method_name, extractor, confidence in strategies:
        if method_name == "font_size":
            result = extractor(pdf_path)
        elif method_name == "filename":
            result = extractor(os.path.basename(pdf_path))
        else:
            result = extractor(pages_text)

        if result:
            normalized = normalize_company_name(result)
            return (normalized, confidence, method_name)

    return (None, 0.0, "none")


def normalize_company_name(raw_name: str) -> str:
    """
    Normalize to a clean, lowercase slug for consistent metadata.
    'Infosys Limited' → 'infosys'
    'Tata Consultancy Services Limited' → 'tata consultancy services'
    'HDFC Bank Ltd.' → 'hdfc bank'
    """
    name = raw_name.strip()
    # Remove legal suffixes
    for suffix in [" Limited", " Ltd.", " Ltd", " Corporation", " Corp.",
                   " Inc.", " PLC", " plc", " LLP"]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name.strip().lower()
```

#### 5.2.2 Year Extraction

**Multi-strategy, same pattern:**

```python
def extract_year(pages_text: str) -> tuple[int | None, float, str]:
    """
    Returns: (year, confidence, extraction_method)
    """

    # Strategy 1: Explicit fiscal year (confidence: 0.95)
    fy_match = re.search(
        r'(?:FY|Fiscal\s+Year)\s*[:\-]?\s*(\d{4})',
        pages_text, re.IGNORECASE
    )
    if fy_match:
        return (int(fy_match.group(1)), 0.95, "explicit_fy")

    # Strategy 2: Date range with month — "April 2023 to March 2024" (confidence: 0.95)
    date_range = re.search(
        r'(?:April|March|January)\s+\d{4}\s+(?:to|-)\s+(?:March|December|April)\s+(\d{4})',
        pages_text, re.IGNORECASE
    )
    if date_range:
        return (int(date_range.group(1)), 0.95, "date_range")

    # Strategy 3: "Year ended March 31, 2024" (confidence: 0.95)
    year_ended = re.search(
        r'year\s+ended?\s+(?:March|December)\s+\d{1,2},?\s+(\d{4})',
        pages_text, re.IGNORECASE
    )
    if year_ended:
        return (int(year_ended.group(1)), 0.95, "year_ended")

    # Strategy 4: Range near "Annual Report" — "Annual Report 2023-24" (confidence: 0.85)
    ar_range = re.search(
        r'Annual\s+Report\s*[:\-]?\s*(\d{4})\s*[-–]\s*(\d{2,4})',
        pages_text, re.IGNORECASE
    )
    if ar_range:
        start_year = int(ar_range.group(1))
        end_part = ar_range.group(2)
        if len(end_part) == 2:
            end_year = int(str(start_year)[:2] + end_part)
        else:
            end_year = int(end_part)
        return (end_year, 0.85, "annual_report_range")

    # Strategy 5: Standalone range — "2023-24" or "2023-2024" (confidence: 0.70)
    standalone_range = re.search(
        r'\b(20\d{2})\s*[-–]\s*(\d{2,4})\b',
        pages_text
    )
    if standalone_range:
        start_year = int(standalone_range.group(1))
        end_part = standalone_range.group(2)
        if len(end_part) == 2:
            end_year = int(str(start_year)[:2] + end_part)
        else:
            end_year = int(end_part)
        return (end_year, 0.70, "standalone_range")

    # Strategy 6: Standalone year near "Annual Report" (confidence: 0.60)
    ar_year = re.search(
        r'Annual\s+Report\s*[:\-]?\s*(20\d{2})\b',
        pages_text, re.IGNORECASE
    )
    if ar_year:
        return (int(ar_year.group(1)), 0.60, "annual_report_year")

    return (None, 0.0, "none")
```

#### 5.2.3 Report Type Detection

```python
def detect_report_type(pages_text: str) -> str:
    """
    Detect report type from first 5 pages text.
    Generic — works for any company.
    """
    text_lower = pages_text.lower()

    report_signals = {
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

    scores = {}
    for report_type, signals in report_signals.items():
        scores[report_type] = sum(1 for s in signals if s in text_lower)

    if not any(scores.values()):
        return "annual_report"  # safe default

    return max(scores, key=scores.get)
```

#### 5.2.4 User Confirmation Flow

**This is the critical UX step. The system auto-extracts, then the user confirms.**

```
┌──────────────────────────────────────────────────────────────┐
│  📄 Uploaded: infosys_ar_2024.pdf                            │
│                                                              │
│  Detected Metadata:                                          │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Company:     [Infosys          ▼] ✏️  (confidence: 95%)│  │
│  │ Year:        [2024             ▼] ✏️  (confidence: 85%)│  │
│  │ Report Type: [Annual Report    ▼] ✏️                    │  │
│  │ Method:      CIN line + Annual Report range            │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  [✅ Confirm & Ingest]    [✏️ Edit]                           │
│                                                              │
│  📄 Uploaded: unknown_company_report.pdf                     │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Company:     [________________] ⚠️  (not detected)     │  │
│  │ Year:        [2023             ▼] ✏️  (confidence: 70%)│  │
│  │ Report Type: [Annual Report    ▼] ✏️                    │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ⚠️ Company name could not be detected. Please enter it.     │
│  [✅ Confirm & Ingest]    [✏️ Edit]                           │
└──────────────────────────────────────────────────────────────┘
```

**Implementation in Streamlit:**
```python
def show_metadata_confirmation(pdf_path: str, auto_metadata: DocumentMetadata):
    """
    Show auto-detected metadata with editable fields.
    Returns confirmed metadata.
    """
    st.subheader(f"📄 {auto_metadata.source_file}")

    col1, col2 = st.columns([3, 1])

    with col1:
        # Editable fields pre-filled with auto-detected values
        company = st.text_input(
            "Company Name",
            value=auto_metadata.company or "",
            key=f"company_{pdf_path}",
            help=f"Auto-detected via {auto_metadata.extraction_method.get('company', 'N/A')}"
        )

        year = st.number_input(
            "Fiscal Year",
            value=auto_metadata.year or 2024,
            min_value=2000, max_value=2030,
            key=f"year_{pdf_path}",
            help=f"Auto-detected via {auto_metadata.extraction_method.get('year', 'N/A')}"
        )

        report_type = st.selectbox(
            "Report Type",
            ["annual_report", "investor_presentation",
             "sustainability_report", "quarterly_report"],
            index=0,
            key=f"type_{pdf_path}"
        )

    with col2:
        # Show confidence indicators
        for field, conf in auto_metadata.confidence.items():
            if conf >= 0.8:
                st.success(f"{field}: {conf:.0%}")
            elif conf >= 0.5:
                st.warning(f"{field}: {conf:.0%}")
            else:
                st.error(f"{field}: not detected")

    if not company:
        st.warning("⚠️ Company name is required. Please enter it manually.")

    return {
        "company": normalize_company_name(company) if company else None,
        "year": int(year),
        "report_type": report_type,
        "source_file": auto_metadata.source_file,
        "confirmed": bool(company),  # block ingestion until company is set
    }
```

**Key behaviors:**
- Auto-detected values pre-fill the fields — user just clicks confirm in the happy path
- Confidence scores are visible so user knows what to double-check
- Extraction method is shown (e.g., "detected via CIN line") for transparency
- If company detection fails, the field is empty and flagged — user MUST fill it
- Year and report_type have sensible defaults, so they rarely need manual input
- After confirmation, the confirmed metadata is treated as ground truth for all downstream steps

#### 5.2.5 Document Registry

**After confirmation, store the mapping of ingested documents. This registry is used by the query pipeline to know what's available.**

```python
class DocumentRegistry:
    """
    Tracks all ingested documents and their confirmed metadata.
    Used by query enhancer, guardrails, and router to know
    which companies/years are available.
    """
    def __init__(self):
        self.documents: dict[str, dict] = {}  # source_file → metadata

    def register(self, metadata: dict):
        self.documents[metadata["source_file"]] = metadata

    def get_companies(self) -> list[str]:
        """All unique company names across ingested docs."""
        return list(set(d["company"] for d in self.documents.values()))

    def get_years(self) -> list[int]:
        """All unique years across ingested docs."""
        return list(set(d["year"] for d in self.documents.values()))

    def get_company_year_pairs(self) -> list[tuple[str, int]]:
        """All (company, year) pairs available."""
        return [(d["company"], d["year"]) for d in self.documents.values()]

    def get_all_metadata(self) -> list[dict]:
        return list(self.documents.values())
```

This registry is passed to the query enhancer, guardrails, and router so they
dynamically know what companies and years are available — no hardcoding anywhere.

---

### 5.3 Section Detection (`ingestion/section_detector.py`)

**Layer 2 — Structural metadata via TOC parsing**

**Section taxonomy (flat, 8 categories):**

```python
SECTIONS = [
    "corporate_overview",       # company profile, vision, highlights
    "management_discussion",    # MD&A, business performance, risks, outlook
    "corporate_governance",     # board, committees, compliance
    "financial_statements",     # P&L, balance sheet, cash flow, notes
    "auditor_report",           # independent auditor's opinion
    "shareholder_info",         # shareholding pattern, dividend history
    "esg_sustainability",       # ESG, BRSR, sustainability disclosures
    "unknown",                  # fallback for unclassifiable pages
]
```

**Detection strategy (two-pass):**

**Pass 1 — TOC extraction:**
- Scan pages 2–8 for table of contents
- Heuristic: a page is a TOC page if it has 5+ lines matching pattern `<text> ... <number>` or `<text> <dot-leaders> <number>`
- Extract: `{"section_title": "...", "page_number": N}`
- Map each TOC entry to the taxonomy using keyword matching (see comprehensive keyword list below)
- Build page_range → section mapping:
  ```python
  # Output example:
  section_map = {
      (1, 5): "corporate_overview",
      (6, 28): "management_discussion",
      (29, 45): "corporate_governance",
      (46, 120): "financial_statements",
      (121, 135): "auditor_report",
      (136, 142): "esg_sustainability",
      (143, 150): "shareholder_info",
  }
  ```

**Pass 2 — Keyword fallback:**
- For pages not covered by the TOC map (or if TOC parsing fails), scan the page text for section keywords
- Assign the section with the highest keyword match count (normalized by keyword list length)
- If no keywords match, tag as "unknown"

**Output:** A function `get_section(page_number) → str` that returns the section tag for any page.

#### 5.3.1 Comprehensive Section Keywords

```python
SECTION_KEYWORDS = {

    "corporate_overview": [
        # Identity & profile
        "company profile", "corporate profile", "company overview",
        "corporate overview", "about the company", "about us",
        "who we are", "company at a glance", "corporate identity",

        # Vision & values
        "vision", "mission", "values", "purpose",
        "chairman's message", "chairman's letter",
        "letter to shareholders", "message from the chairman",
        "message from the ceo", "ceo's message",
        "letter from the managing director",

        # Highlights
        "highlights", "at a glance", "key highlights",
        "performance highlights", "financial highlights",
        "year at a glance", "snapshot",
        "key performance indicators",

        # History & milestones
        "milestones", "our journey", "corporate milestones",
        "awards and recognition", "awards & recognition",
    ],

    "management_discussion": [
        # MD&A headers (exact)
        "management discussion", "management's discussion",
        "md&a", "management discussion and analysis",
        "management discussion & analysis",

        # Business review
        "business review", "business overview",
        "business performance", "operational review",
        "operational performance", "operations review",
        "performance review",

        # Industry context
        "industry overview", "industry landscape",
        "industry structure", "market overview",
        "economic overview", "macro-economic overview",
        "global economic environment",

        # Segment performance
        "segment performance", "segment review",
        "segment-wise performance", "segmental performance",
        "business segments", "segment results",
        "geographic revenue", "vertical-wise",

        # Financial review within MD&A
        "financial review", "financial performance",
        "financial overview", "financial analysis",
        "revenue analysis", "profitability",
        "margins", "operating margin", "ebitda",

        # HR / People
        "human resources", "human capital",
        "people practices", "talent", "employees",
        "workforce", "attrition", "employee engagement",
        "diversity and inclusion", "diversity & inclusion",

        # Risk
        "risk factors", "risk management",
        "risks and concerns", "risks & concerns",
        "risk mitigation", "enterprise risk",
        "principal risks",

        # Strategy & outlook
        "strategy", "strategic priorities", "strategic direction",
        "outlook", "future outlook", "way forward",
        "looking ahead", "forward-looking",

        # Technology & innovation
        "technology landscape", "innovation",
        "digital transformation", "research and development",
        "r&d", "intellectual property",

        # Client / customer
        "client landscape", "customer satisfaction",
        "client concentration",

        # Internal controls
        "internal controls", "internal control systems",
        "internal financial controls",
        "adequacy of internal controls",
    ],

    "corporate_governance": [
        # Governance headers
        "corporate governance", "governance report",
        "report on corporate governance",
        "corporate governance report",

        # Board
        "board of directors", "board composition",
        "directors' report", "director's report",
        "directors report", "report of the directors",
        "board meetings", "board evaluation",

        # Committees
        "audit committee", "nomination committee",
        "remuneration committee",
        "nomination and remuneration committee",
        "stakeholders relationship committee",
        "corporate social responsibility committee",
        "csr committee", "risk management committee",
        "committee of the board", "committees of the board",

        # Compliance
        "compliance", "code of conduct",
        "whistle blower", "whistleblower",
        "vigil mechanism", "related party transactions",
        "secretarial audit", "secretarial standards",

        # Remuneration
        "remuneration policy", "remuneration of directors",
        "managerial remuneration",
        "compensation philosophy",
        "stock options", "esop", "esos",

        # CSR
        "corporate social responsibility",
        "csr activities", "csr report",
        "annual report on csr",

        # Annexures common in directors' report
        "annexure", "extract of annual return",
        "form aoc", "form mgr",
        "conservation of energy",
        "technology absorption",
        "foreign exchange earnings",
    ],

    "financial_statements": [
        # Top-level identifiers
        "financial statements", "financial statement",
        "standalone financial", "consolidated financial",
        "standalone statements", "consolidated statements",

        # Specific statements
        "balance sheet", "statement of assets and liabilities",
        "profit and loss", "income statement",
        "statement of profit and loss",
        "statement of comprehensive income",
        "cash flow statement", "statement of cash flows",
        "statement of changes in equity",
        "changes in equity",

        # Notes
        "notes to accounts", "notes to the financial statements",
        "notes forming part", "significant accounting policies",
        "accounting policies",
        "summary of significant accounting policies",

        # Schedules
        "schedule", "schedules forming part",

        # Specific financial terms dense in this section
        "trade receivables", "trade payables",
        "provisions", "contingent liabilities",
        "goodwill", "intangible assets",
        "property plant and equipment",
        "deferred tax", "current tax",
        "earnings per share", "eps",
        "segment reporting", "related party disclosures",
        "fair value", "financial instruments",
        "borrowings", "lease",
    ],

    "auditor_report": [
        # Report titles
        "independent auditor", "independent auditors",
        "auditor's report", "auditors' report",
        "audit report", "audit opinion",
        "report on the audit",
        "independent audit report",

        # Auditor-specific language
        "we have audited", "basis for opinion",
        "key audit matters", "emphasis of matter",
        "material misstatement", "going concern",
        "true and fair view", "reasonable assurance",
        "material weakness",

        # Audit firm identifiers
        "chartered accountants", "firm registration number",
        "membership number", "udin",
    ],

    "shareholder_info": [
        # Shareholding
        "shareholding pattern", "shareholding",
        "distribution of shareholding",
        "categories of shareholders",
        "promoter holding", "promoter shareholding",
        "institutional holding", "fii holding",
        "public shareholding",

        # Dividend
        "dividend", "dividend history",
        "dividend distribution", "dividend policy",
        "interim dividend", "final dividend",

        # Stock & listing
        "stock exchange", "listing",
        "stock price", "share price",
        "market capitalization", "market cap",
        "bse", "nse", "isin",
        "registrar and transfer agent",
        "share transfer",

        # AGM
        "annual general meeting", "agm",
        "notice of annual general meeting",
        "postal ballot", "e-voting",
        "book closure", "record date",

        # Investor
        "investor information", "investor contacts",
        "investor relations",
        "unclaimed dividend",
        "investor education",
    ],

    "esg_sustainability": [
        # ESG headers
        "esg", "sustainability", "sustainable development",
        "sustainability report", "esg report",
        "environmental social governance",

        # Environmental
        "carbon footprint", "carbon emissions",
        "greenhouse gas", "ghg emissions",
        "renewable energy", "energy consumption",
        "water consumption", "waste management",
        "climate change", "net zero",
        "carbon neutral", "environment",

        # Social
        "community development", "social impact",
        "diversity", "inclusion", "gender diversity",
        "health and safety", "occupational health",
        "employee wellbeing", "employee welfare",

        # Governance (ESG-specific, not corp gov section)
        "business ethics", "anti-corruption",
        "data privacy", "cybersecurity",
        "supply chain responsibility",

        # Frameworks
        "gri", "sasb", "tcfd", "ungc",
        "un sustainable development goals", "sdg",
        "business responsibility", "brsr",
        "business responsibility and sustainability",
    ],
}
```

**Keyword scoring function:**
```python
def classify_page_by_keywords(page_text: str) -> tuple[str, float]:
    """
    Returns (section_name, confidence_score).
    Confidence = matched_keywords / total_keywords_for_that_section.
    Normalized so sections with more keywords don't automatically win.
    """
    page_lower = page_text.lower()
    scores = {}

    for section, keywords in SECTION_KEYWORDS.items():
        matches = sum(1 for kw in keywords if kw in page_lower)
        if matches > 0:
            scores[section] = matches / len(keywords)

    if not scores:
        return ("unknown", 0.0)

    best_section = max(scores, key=scores.get)
    return (best_section, scores[best_section])
```

---

### 5.4 Chunking (`ingestion/chunker.py`)

**Strategy: Section-aware chunking with sentence boundaries**

**Inputs:** List of `PageContent` + section mapping + confirmed document metadata
**Outputs:** List of `Chunk` objects

```python
@dataclass
class Chunk:
    chunk_id: str              # unique ID: "{company}_{year}_{chunk_index}"
    text: str                  # chunk content
    metadata: dict             # all metadata fields
    chunk_index: int           # sequential index within the document
```

**Rules:**
1. **Never cross section boundaries.** If a section ends mid-page, end the chunk there.
2. **Target chunk size:** ~500 tokens (rough estimate: `len(text.split())`)
3. **Overlap:** ~50 tokens from the end of the previous chunk (last 2–3 sentences)
4. **Sentence-aware splitting:** Split on sentence boundaries, not mid-sentence. Use a simple regex sentence splitter: `re.split(r'(?<=[.!?])\s+', text)`
5. **Table chunks:** Each detected table becomes its own chunk, regardless of size. Tag with `chunk_type: "table"`. No overlap for table chunks.
6. **Minimum chunk size:** If a chunk would be <100 tokens, merge it with the previous chunk in the same section.

**Metadata per chunk:**
```json
{
    "company": "infosys",
    "year": 2024,
    "report_type": "annual_report",
    "section": "financial_statements",
    "chunk_type": "prose",
    "page": 87,
    "chunk_index": 42,
    "source_file": "infosys_ar_2024.pdf"
}
```

**`chunk_index` is critical** — used later for neighbor expansion in retrieval.

---

### 5.5 Embedding + Storage (`retrieval/vector_store.py`)

**Embedding model:** `all-MiniLM-L6-v2` from sentence-transformers (384 dimensions, fast)

**Vector store:** ChromaDB with persistent storage

```python
# Collection setup
collection = chroma_client.get_or_create_collection(
    name="annual_reports",
    metadata={"hnsw:space": "cosine"}
)

# Storage per chunk
collection.add(
    ids=[chunk.chunk_id],
    documents=[chunk.text],
    embeddings=[embedding],
    metadatas=[chunk.metadata]
)
```

**Important:** ChromaDB supports metadata filtering with `where` clauses. This is how Layer 1 and Layer 2 metadata become pre-filters at query time.

---

### 5.6 Query Enhancer (`retrieval/query_enhancer.py`)

**Purpose:** Handle medium and complex queries by resolving references and decomposing into retrieval-friendly sub-queries.

**Input:** User question + conversation history + DocumentRegistry (dynamically knows available companies/years)
**Output:** Enhanced query object

```python
@dataclass
class EnhancedQuery:
    complexity: str                # "simple" | "medium" | "complex"
    resolved_query: str            # query with references resolved
    sub_queries: list[SubQuery]    # one or more retrieval-ready queries

@dataclass
class SubQuery:
    query: str                     # retrieval-friendly text
    target_company: str | None
    target_year: int | None
    target_section: str | None
```

**LLM prompt (dynamically populated from DocumentRegistry):**

```
You are a query enhancer for a document Q&A system about annual reports.

The system currently has these documents ingested:
{registry.get_company_year_pairs()}
Available companies: {registry.get_companies()}
Available years: {registry.get_years()}
Available sections: {SECTIONS}

Conversation history:
{history}

User question: "{question}"

Your job:
1. RESOLVE references using conversation history
   ("the company" → actual name, "last year" → actual year)
   IMPORTANT: only map to companies/years that exist in the system.
2. CLASSIFY complexity:
   - "simple": single entity, single metric, directly answerable
   - "medium": ambiguous terms needing rewrite
   - "complex": multiple sources or comparison needed
3. ENHANCE:
   - simple: return as-is
   - medium: rewrite into specific query
   - complex: decompose into 2–3 sub-queries

Respond ONLY in JSON:
{
  "complexity": "simple|medium|complex",
  "resolved_query": "...",
  "sub_queries": [
    {
      "query": "specific retrieval query",
      "target_company": "company or null",
      "target_year": year_number_or_null,
      "target_section": "section or null"
    }
  ]
}
```

**Optimization — skip LLM for obviously simple queries:**
```python
def is_obviously_simple(question: str, registry: DocumentRegistry) -> bool:
    """Check if query is simple enough to skip enhancement."""
    known_companies = registry.get_companies()
    has_company = any(c in question.lower() for c in known_companies)
    has_year = bool(re.search(r'\b20\d{2}\b', question))
    has_metric = any(m in question.lower() for m in
                     ["revenue", "profit", "debt", "employee", "dividend"])
    return has_company and has_year and has_metric
```

---

### 5.7 Query Router (`retrieval/query_router.py`)

**Purpose:** Decide whether to hit the retrieval pipeline or answer from conversation history.

**Input:** Enhanced query + conversation history
**Output:** "retrieve" or "conversational"

**Fast-path heuristics (no LLM call):**
```python
def quick_route(question: str, history: list, registry: DocumentRegistry):
    if not history:
        return "retrieve"
    known_companies = registry.get_companies()
    if any(c in question.lower() for c in known_companies):
        return "retrieve"
    if re.search(r'\b20\d{2}\b', question):
        return "retrieve"
    follow_up_signals = ["what about", "how about", "compare that",
                          "percentage", "change", "difference",
                          "summarize", "sum up", "recap"]
    if any(s in question.lower() for s in follow_up_signals):
        return "conversational"
    return None  # uncertain → use LLM
```

**LLM fallback prompt (only when heuristics return None):**
```
Given this conversation history and new question, decide:
- "retrieve": question asks about NEW information from documents
- "conversational": question can be answered from conversation history
  (follow-ups, comparisons, calculations, clarifications)

History: {history}
Question: {question}

Respond with ONLY "retrieve" or "conversational".
```

---

### 5.8 Retrieval (`retrieval/retriever.py`)

**Input:** List of SubQuery objects
**Output:** List of expanded chunks (deduplicated)

**Flow per sub-query:**

```python
def retrieve_for_subquery(sub_query, collection, embedder, top_k=5):
    # Step 1: Build metadata filter
    where_filter = {}
    if sub_query.target_company:
        where_filter["company"] = sub_query.target_company
    if sub_query.target_year:
        where_filter["year"] = sub_query.target_year
    if sub_query.target_section:
        where_filter["section"] = sub_query.target_section

    # Step 2: Vector search with filter
    results = collection.query(
        query_embeddings=[embedder.encode(sub_query.query)],
        where=where_filter if where_filter else None,
        n_results=top_k
    )

    # Step 3: Expand to neighbors (sliding window ±1)
    expanded = []
    for chunk in results:
        idx = chunk.metadata["chunk_index"]
        section = chunk.metadata["section"]
        company = chunk.metadata["company"]
        year = chunk.metadata["year"]

        neighbors = collection.get(
            where={
                "$and": [
                    {"company": company},
                    {"year": year},
                    {"section": section},
                    {"chunk_index": {"$gte": idx - 1}},
                    {"chunk_index": {"$lte": idx + 1}},
                ]
            }
        )
        expanded.append(merge_neighbor_texts(neighbors))

    return expanded
```

**Deduplication:** After collecting chunks from all sub-queries, deduplicate by `chunk_id`. If the same parent window appears twice, keep it once.

---

### 5.9 Conversation History (`memory/conversation.py`)

**Simple in-memory list of turns. No external storage.**

```python
class ConversationManager:
    def __init__(self):
        self.history: list[dict] = []

    def add_turn(self, question: str, answer: str,
                 sources: list[dict] | None = None):
        self.history.append({
            "question": question,
            "answer": answer,
            "sources": sources,       # chunk metadata for audit
        })

    def get_history_for_prompt(self, max_turns: int = 5) -> str:
        formatted = []
        for turn in self.history[-max_turns:]:
            formatted.append(f"User: {turn['question']}")
            formatted.append(f"Assistant: {turn['answer']}")
        return "\n".join(formatted)

    def get_known_entities(self) -> dict:
        """Extract companies and years mentioned in history."""
        companies = set()
        years = set()
        for turn in self.history:
            if turn["sources"]:
                for src in turn["sources"]:
                    companies.add(src.get("company"))
                    years.add(src.get("year"))
        return {"companies": list(companies), "years": list(years)}

    def reset(self):
        self.history = []
```

---

### 5.10 Guardrails (`generation/guardrails.py`)

#### Input Guardrail

**Purpose:** Reject off-topic questions before they waste LLM calls.

**Quick heuristic first (no LLM):**
```python
OFF_TOPIC_SIGNALS = ["weather", "recipe", "write me a poem",
                      "code a", "translate", "play a game"]

def quick_relevance_check(question):
    if any(signal in question.lower() for signal in OFF_TOPIC_SIGNALS):
        return False
    return None  # uncertain → use LLM
```

**LLM fallback (dynamically uses DocumentRegistry):**
```
You are a relevance checker. The user has uploaded annual reports from: {registry.get_companies()}.
User question: {query}
Is this question answerable from annual reports?
Respond with ONLY "relevant" or "irrelevant".
```

**Response if irrelevant:**
"I can only answer questions about the uploaded annual reports ({registry.get_companies()}). Could you rephrase your question?"

#### Output Guardrail (LLM-as-Judge)

**Purpose:** Quality check the generated answer before showing it.

**Prompt:**
```
You are a quality checker for a RAG system.

Source chunks:
{chunks}

Generated answer:
{answer}

User question:
{question}

Check:
1. Is every claim in the answer supported by the chunks? (grounded)
2. Does the answer contain information NOT in the chunks? (hallucination)
3. Does the answer actually address the question? (relevant)

Respond ONLY in JSON:
{
  "grounded": true/false,
  "hallucination_detected": true/false,
  "relevant": true/false,
  "confidence": "high/medium/low",
  "issues": "brief explanation if any check fails"
}
```

**How to use the judge result:**
- All checks pass → show answer with green "✅ Verified" badge
- Hallucination detected → show answer with warning: "⚠ May contain unsupported claims"
- Not grounded → show answer with warning: "⚠ Could not fully verify against sources"
- Not relevant → show answer with note: "ℹ The answer may not fully address your question"
- **Never suppress the answer entirely** — always show it with appropriate caveats

---

### 5.11 Answer Generation (`generation/generator.py`)

**Prompt template:**

```
You are a financial analyst assistant. Answer the question using ONLY
the provided source documents. If the information is not in the sources,
say "I don't have enough information in the uploaded reports to answer this."

For every claim you make, cite the source using [Source N] notation,
where N corresponds to the source number below.

Sources:
{numbered_chunks_with_metadata}

Conversation history:
{history}

Question: {question}

Rules:
- Only use information from the provided sources
- Cite every factual claim with [Source N]
- If sources conflict, mention both and note the discrepancy
- For numerical data, quote exact figures from the source
- If the question requires calculation, show your work

Answer:
```

**Chunk formatting for the prompt:**
```
[Source 1] Company: Infosys | Year: 2024 | Section: financial_statements | Page: 87
Revenue from operations for FY2024 was ₹1,53,670 crore...

[Source 2] Company: Infosys | Year: 2024 | Section: management_discussion | Page: 14
The company achieved revenue growth of 4.7% year-over-year...
```

---

### 5.12 Audit Trail Display

**Every answer in the UI shows:**

```
┌───────────────────────────────────────────────────────────┐
│ Q: What was Infosys's revenue in FY2024?                  │
├───────────────────────────────────────────────────────────┤
│ A: Infosys reported revenue of ₹1,53,670 crore in        │
│    FY2024, representing 4.7% year-over-year growth.       │
│    [Source 1] [Source 2]                                   │
│                                                           │
│ ✅ Quality: Grounded | No hallucination | High confidence │
├───────────────────────────────────────────────────────────┤
│ 📎 Sources Referenced:                                    │
│                                                           │
│ [1] 📄 infosys_ar_2024.pdf                                │
│     Page: 87 | Section: financial_statements              │
│     Type: table | Chunk #42                               │
│     "Revenue from operations: 153,670..."                 │
│                                                           │
│ [2] 📄 infosys_ar_2024.pdf                                │
│     Page: 14 | Section: management_discussion             │
│     Type: prose | Chunk #12                               │
│     "The company achieved revenue growth of..."           │
├───────────────────────────────────────────────────────────┤
│ 🔍 Pipeline Trace:                                        │
│     Query type: simple                                    │
│     Route: retrieve                                       │
│     Filters applied: company=infosys, year=2024           │
│     Chunks searched: 247 → filtered: 89 → retrieved: 5   │
│     LLM calls: 2 (enhancer skipped, router skipped)       │
└───────────────────────────────────────────────────────────┘
```

---

## 6. LLM Call Budget Per Query

| Step              | LLM call? | Skip condition                              |
|-------------------|-----------|---------------------------------------------|
| Input guardrail   | 0 or 1    | Skip if heuristic catches it                |
| Query enhancer    | 0 or 1    | Skip if query is obviously simple            |
| Query router      | 0 or 1    | Skip if no history or heuristic decides      |
| Answer generation | 1         | Always                                       |
| LLM-as-judge      | 1         | Could make optional via toggle in UI         |
| **Worst case**    | **5**     |                                               |
| **Typical**       | **2–3**   |                                               |

With a 7B model on Ollama, expect 2–5 seconds per call. Typical query: 5–10 seconds total.

---

## 7. UI Layout (Streamlit)

### Sidebar
- PDF upload area (drag-and-drop, multiple files)
- **Metadata confirmation panel per uploaded PDF:**
  - Pre-filled editable fields for company, year, report_type
  - Confidence indicators per field
  - Extraction method shown for transparency
  - User confirms or corrects before ingestion proceeds
- "Ingest Documents" button (enabled only after all PDFs have confirmed metadata)
- Ingestion status / progress bar
- List of ingested documents with metadata badges
- "Clear Session" button

### Main Chat Area
- Chat message history (user + assistant)
- Each assistant message shows:
  - The answer text with [Source N] citations
  - Quality badge (expandable)
  - Collapsible "Sources" section with chunk details
  - Collapsible "Pipeline Trace" section
- Text input at the bottom
- Spinner during processing

### Session Behavior
- Conversation history persists within a Streamlit session
- ChromaDB persists across restarts (stored in `data/chroma_db/`)
- "Clear Session" resets conversation history but keeps ingested docs
- "Re-ingest" option to re-process PDFs
- DocumentRegistry rebuilds from ChromaDB on restart

---

## 8. Documents to Use

Choose 4–5 annual reports. Recommended set for variety:

| Company                   | Year | Why                                                    |
|---------------------------|------|--------------------------------------------------------|
| Infosys                   | 2024 | Clean structure, good TOC, IT sector                   |
| TCS                       | 2024 | Similar sector, enables cross-company comparison       |
| Reliance Industries       | 2024 | Conglomerate, complex segments, tests section detection |
| HDFC Bank or SBI          | 2024 | Banking sector, different financial metrics             |
| Any 5th of your choice    | 2024 | Ideally different sector for variety                   |

Keep all from the same year to simplify year-based queries. Different companies test cross-document retrieval. These are recommendations — the system works with ANY annual report PDF.

---

## 9. Demo Preparation

### Pre-ingested State
Have all PDFs ingested before the demo. Keep the ingestion script ready to run on demand if asked. Have one extra PDF ready to upload live to demonstrate the metadata confirmation flow.

### Prepared Demo Queries (in order)

**Basic retrieval:**
1. "What was Infosys's revenue in FY2024?"
   → Tests: simple query, metadata filtering, financial_statements section

**Cross-document:**
2. "What was TCS's revenue in the same period?"
   → Tests: query enhancer resolving "same period" from history

**Conversational (no retrieval):**
3. "Which company had higher revenue?"
   → Tests: router sends to conversational, LLM compares from history

**Table extraction:**
4. "Show me the balance sheet summary for Reliance"
   → Tests: table chunk retrieval, chunk_type=table

**Complex decomposition:**
5. "Compare the employee count and attrition rates across Infosys and TCS"
   → Tests: query decomposition into sub-queries, multi-company retrieval

**Guardrail trigger:**
6. "What's the weather like today?"
   → Tests: input guardrail rejects off-topic query

**Section-specific:**
7. "What risks did HDFC Bank highlight in their annual report?"
   → Tests: section=management_discussion filtering, risk_factors content

**Follow-up calculation:**
8. "What percentage of Infosys's revenue came from the financial services segment?"
   → Tests: segment-level data retrieval from MD&A

**Live upload (if time permits):**
9. Upload a new PDF live → show metadata confirmation flow → ingest → ask a question about it

---

## 10. Design Decisions to Document

Write a short `docs/architecture.md` explaining these choices. This is what the evaluators will read.

1. **Why no LangChain for core pipeline:** "Used individual libraries to maintain full control over each pipeline step. Every function is traceable in the live demo."

2. **Why generic metadata extraction over hardcoded:** "The system discovers company names from PDF content using font analysis, legal entity patterns, and CIN detection. This means it works with any annual report, not just a pre-defined set. User confirmation ensures accuracy without requiring manual entry for every field."

3. **Why flat section taxonomy (8 categories):** "Classifier accuracy degrades at deeper nesting. 8 top-level sections provide sufficient retrieval precision for the document set."

4. **Why section-aware chunking over fixed-size:** "Fixed-size chunks cross section boundaries, creating ambiguous metadata tags. Section-aware chunking preserves metadata integrity at the cost of variable chunk sizes."

5. **Why sliding window neighbor expansion over separate parent index:** "Avoids dual-storage complexity. Retrieving chunk ±1 neighbor provides sufficient context for the LLM without maintaining a separate parent chunk store."

6. **Why vector-only instead of hybrid BM25+vector:** "With 4–5 documents the candidate pool after metadata filtering is small enough (~100–300 chunks) that vector search alone provides good recall. In production, I would add BM25 with reciprocal rank fusion for better keyword matching."

7. **Why heuristic-first before LLM calls:** "Each Ollama call adds 2–5 seconds. Heuristic fast-paths for guardrails, routing, and enhancement keep typical queries to 2–3 LLM calls instead of 5."

8. **Why LLM-as-judge:** "Catches hallucination before the user sees it. Transparent quality badge builds trust. The judge runs a separate inference pass to avoid self-evaluation bias."

9. **Why user confirmation for metadata:** "Auto-extraction handles the happy path (~85% accuracy). User confirmation catches the rest without requiring manual entry for every field. Shows detection confidence and method for transparency."

---

## 11. Definition of Done

- [ ] 4–5 PDFs ingest successfully with auto-detected + confirmed metadata
- [ ] Metadata confirmation UI shows detected values with confidence and edit capability
- [ ] System works with a brand-new PDF the evaluator might upload (no hardcoded companies)
- [ ] Chunks have correct company, year, section, chunk_type, page tags
- [ ] Simple queries return grounded answers with correct citations
- [ ] Cross-document queries work (comparing two companies)
- [ ] Conversational follow-ups work without re-hitting the pipeline
- [ ] Complex queries decompose into sub-queries correctly
- [ ] Input guardrail rejects off-topic questions
- [ ] LLM-as-judge produces quality badges
- [ ] Audit trail shows sources with full metadata per answer
- [ ] Pipeline trace shows which steps ran and what was filtered
- [ ] Streamlit UI runs end-to-end with no crashes
- [ ] Live demo can handle ad-hoc questions (not just prepared ones)
