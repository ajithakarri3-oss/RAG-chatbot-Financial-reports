# RAG Chatbot for Financial Reports

A production-quality Retrieval-Augmented Generation (RAG) chatbot for querying Indian company financial documents — annual reports, earnings transcripts, investor presentations, and sustainability reports.

Built with ChromaDB, sentence-transformers, hybrid BM25 + vector search, and LLM generation via OpenRouter (Gemini 2.5 Pro) or local Ollama.

---

## Features

- **Multi-document ingestion** — Upload PDF annual reports, quarterly transcripts, or investor presentations; each is parsed, chunked, and indexed automatically.
- **Hybrid retrieval** — Combines dense vector search (all-MiniLM-L6-v2) with sparse BM25 (rank_bm25), merged via Reciprocal Rank Fusion (RRF). Exact numbers and named entities surface correctly alongside semantic matches.
- **Section-aware chunking** — Pages are classified into sections (financial_statements, management_discussion, corporate_overview, auditor_report, corporate_governance, notes_to_accounts) before chunking. Chunks carry section metadata for targeted retrieval.
- **Smart metadata extraction** — Company name, fiscal year, and report type are extracted from each document automatically. Legal-suffix patterns (Limited / Ltd / Inc / Corp / PLC) anchor company identification.
- **Report-type aware filtering** — Annual reports use section-filtered retrieval; transcripts and investor presentations skip section constraints so no relevant chunk is left behind.
- **Cascade-relaxed retrieval** — Queries start with strict filters (company + year + section), automatically relax through drop-section → drop-year → no-filter until enough chunks are found.
- **LLM-as-judge quality scoring** — Every generated answer is rated on a 0–10 scale; a badge (Excellent / Good / Fair / Poor) appears inline with the response.
- **Full pipeline trace** — Expandable per-message panel shows sub-queries, filters applied, relax-step, hybrid breakdown (top-5 BM25 vs. vector vs. merged), and retrieved chunks.
- **Inspect DB sidebar** — Live view of the last retrieval, global DB stats (chunks by section/company/year), and chunk browsing with metadata filters.
- **OpenRouter + Ollama support** — Switch between cloud (OpenRouter API key required) and local inference from the sidebar.

---

## Architecture

```
PDF upload
    │
    ▼
ingestion/pdf_parser.py       — PyMuPDF + pdfplumber; scanned-page detection
ingestion/section_detector.py — keyword scoring against SECTION_KEYWORDS taxonomy
ingestion/chunker.py          — sentence-boundary chunking (500 tok, 50 overlap)
ingestion/metadata_extractor.py — company / year / report_type extraction
ingestion/pipeline.py         — orchestrates parse → detect → chunk → embed → store
    │
    ▼
retrieval/vector_store.py     — ChromaDB PersistentClient, cosine HNSW, dim=384
retrieval/bm25_index.py       — BM25Okapi index, post-filter on metadata
retrieval/query_enhancer.py   — company/year/section resolution; LLM sub-query split
retrieval/retriever.py        — hybrid RRF merge; 4-level cascade relaxation
    │
    ▼
generation/prompt_templates.py — context assembly, citation formatting
generation/llm_client.py      — OllamaClient / OpenRouterClient (same interface)
generation/generator.py        — prompt → LLM → answer with inline citations
generation/guardrails.py       — LLM-as-judge quality scorer
generation/trace.py            — structured trace object per turn
    │
    ▼
app.py                         — Streamlit UI
```

---

## Quick Start

### 1. Clone

```bash
git clone https://github.com/ajithakarri3-oss/RAG-chatbot-Financial-reports.git
cd RAG-chatbot-Financial-reports
```

### 2. Python environment

Python 3.11 recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment variables

Copy `.env.example` to `.env` and fill in:

```env
# Required for OpenRouter backend
OPENROUTER_API_KEY=your_openrouter_api_key_here

# Optional overrides
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_HOST=http://localhost:11434
OPENROUTER_MODEL=google/gemini-2.5-pro
```

Get a free OpenRouter API key at [openrouter.ai](https://openrouter.ai).

### 4. Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Usage

1. **Upload** — Drag a PDF into the sidebar upload widget. The pipeline runs automatically: parse → section-detect → chunk → embed → store.
2. **Confirm metadata** — The extracted company name and year are shown for review. Edit if needed, then click Confirm.
3. **Ask questions** — Type in the chat box. Example queries:
   - *"What was the total revenue for FY2024?"*
   - *"Summarise the risk factors disclosed in the annual report."*
   - *"What is the EBITDA margin trend over the last two years?"*
   - *"Who is the Head of Investor Relations?"*
4. **Inspect retrieval** — Expand **Pipeline trace** under any answer to see exactly which chunks were retrieved and why. Open **Inspect DB** in the sidebar to browse the database.

---

## Project Structure

```
├── app.py                    # Streamlit app entry point
├── config/
│   ├── settings.py           # All tunable constants (paths, models, thresholds)
│   └── section_taxonomy.py   # SECTION_KEYWORDS classification taxonomy
├── ingestion/
│   ├── pdf_parser.py         # PDF text extraction (PyMuPDF + pdfplumber fallback)
│   ├── section_detector.py   # Keyword-score page → section classification
│   ├── chunker.py            # Sentence-aware chunking with overlap
│   ├── metadata_extractor.py # Company / year / report_type extraction + DocumentRegistry
│   └── pipeline.py           # End-to-end ingest orchestrator
├── retrieval/
│   ├── vector_store.py       # ChromaDB wrapper (upsert, query, clear, list)
│   ├── bm25_index.py         # BM25 wrapper with metadata post-filter
│   ├── query_enhancer.py     # Query → sub-queries with company/year/section targets
│   ├── query_router.py       # Routes queries between single-doc and multi-doc paths
│   └── retriever.py          # Hybrid RRF retrieval with cascade relaxation
├── generation/
│   ├── llm_client.py         # OllamaClient + OpenRouterClient with JSON retry
│   ├── prompt_templates.py   # System + user prompt builders
│   ├── generator.py          # Context assembly → LLM → answer
│   ├── guardrails.py         # LLM-as-judge quality scoring
│   └── trace.py              # Per-turn structured trace
├── memory/
│   └── conversation.py       # Sliding-window conversation history (5 turns)
├── scripts/
│   ├── ingest.py             # CLI: ingest a PDF from command line
│   ├── query.py              # CLI: ask a question without the UI
│   └── inspect_db.py         # CLI: inspect ChromaDB contents
├── tests/                    # pytest test suite (167 tests)
│   ├── conftest.py
│   ├── test_bm25_index.py
│   ├── test_hybrid_retrieval.py
│   ├── test_metadata_extractor.py
│   └── ...
├── data/
│   ├── pdfs/                 # Uploaded PDFs (gitignored)
│   └── chroma_db/            # ChromaDB persistence (gitignored)
├── requirements.txt
└── .env                      # API keys (gitignored)
```

---

## Configuration

All constants are in [config/settings.py](config/settings.py):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Local Ollama model |
| `OPENROUTER_DEFAULT_MODEL` | `google/gemini-2.5-pro` | Cloud model via OpenRouter |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers embedding model |
| `EMBEDDING_DIM` | `384` | Embedding dimension |
| `CHUNK_SIZE_TOKENS` | `500` | Target chunk size |
| `CHUNK_OVERLAP_TOKENS` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Chunks returned per sub-query |
| `MAX_HISTORY_TURNS` | `5` | Conversation turns kept in context |

Section keyword taxonomy is in [config/section_taxonomy.py](config/section_taxonomy.py) — edit to tune section classification for different document types.

---

## Running Tests

```bash
python -m pytest -v
```

167 tests covering chunking, section detection, metadata extraction, BM25, hybrid retrieval, query enhancement, generation, and guardrails.

---

## LLM Backends

### OpenRouter (default, recommended)

Set `OPENROUTER_API_KEY` in `.env`. The default model is `google/gemini-2.5-pro`. Any model available on [openrouter.ai](https://openrouter.ai/models) can be used.

### Ollama (local, offline)

Install [Ollama](https://ollama.ai) and pull a model:

```bash
ollama pull qwen2.5:7b
```

Switch to the Ollama backend from the sidebar LLM selector in the app.

---

## Tech Stack

| Layer | Technology |
|---|---|
| PDF parsing | PyMuPDF (fitz), pdfplumber |
| Embedding | sentence-transformers `all-MiniLM-L6-v2` |
| Vector DB | ChromaDB (PersistentClient, cosine HNSW) |
| Sparse retrieval | rank_bm25 (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (k=60) |
| LLM (cloud) | Gemini 2.5 Pro via OpenRouter |
| LLM (local) | Ollama (qwen2.5:7b) |
| UI | Streamlit |
| Testing | pytest + reportlab |

---

## Limitations

- Scanned PDFs (image-only pages) return minimal text; OCR is not built in.
- Company name extraction relies on the legal-name suffix (`Limited`, `Ltd`, etc.) appearing in the first 3 pages. Documents without a visible legal name fall back to manual entry in the sidebar.
- BM25 index is rebuilt in memory on every app start (~1–2 s for a few thousand chunks).
- ChromaDB is a single-node local store; not designed for multi-user concurrent writes.
