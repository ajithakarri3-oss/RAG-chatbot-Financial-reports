# Architecture: Annual Report RAG Chatbot

## Overview

A local Streamlit chatbot that ingests 4–5 annual report PDFs, stores their content in ChromaDB, and answers grounded, cited questions using a locally-running Ollama LLM. Every pipeline step is wired manually — no LangChain or LlamaIndex.

---

## Design Decisions

### 1. No LangChain for the core pipeline

I wired every component — PDF parsing, chunking, embedding, retrieval, generation — individually rather than through a framework abstraction. This keeps every function visible and debuggable during the demo: if retrieval returns unexpected chunks, I can print `store.query(...)` directly without unwrapping a chain. Frameworks add convenience at the cost of tracability, and for a demo that must explain itself, tracability wins.

### 2. Generic metadata extraction over hardcoded company names

The system discovers company names at ingest time using four independent strategies: largest-font text on the cover page, legal entity name patterns (`Limited`, `Corp`, `Inc`), CIN number line proximity, and filename parsing. Confidence scores from each strategy determine which wins. The user confirmation panel then shows detected values with edit boxes, so the ~15% of cases where extraction is imperfect never block ingestion. No company name appears as a hardcoded string anywhere in the pipeline code.

### 3. Flat 8-category section taxonomy

The taxonomy has exactly eight sections: `corporate_overview`, `management_discussion`, `corporate_governance`, `financial_statements`, `auditor_report`, `shareholder_info`, `esg_sustainability`, and `unknown`. Deeper nesting (e.g. splitting financial statements into sub-schedules) degrades keyword classifier accuracy and makes retrieval filters harder to reason about. Eight categories are granular enough for meaningful metadata filtering while staying reliable enough to classify from keyword density alone.

### 4. Section-aware chunking over fixed-size sliding window

A naive fixed-size chunker creates chunks that straddle section boundaries — a chunk might contain both the last sentence of MD&A and the first sentence of Financial Statements, making its metadata tag ambiguous. By grouping pages by section first and only chunking within a group, every chunk has a single unambiguous section tag. The trade-off is variable chunk sizes, which we bound with a min (100 tokens, merge up) and max (500 tokens, split at sentence boundary).

### 5. Sliding-window neighbor expansion over a parent-chunk index

After vector search returns a hit at `chunk_index = N`, the retriever fetches chunks `N-1` and `N+1` from the same section/company/year. This gives the LLM enough surrounding context to answer questions that depend on adjacent sentences without maintaining a second "parent" collection in ChromaDB. The simplicity trade-off is that we always expand ±1 even when the hit is already context-complete — acceptable given the small document set.

### 6. Vector-only retrieval, no BM25 hybrid

With 4–5 documents, metadata filtering (company + year + section) reduces the candidate pool to roughly 100–300 chunks before vector search runs. In that regime, cosine similarity on `all-MiniLM-L6-v2` embeddings provides good recall without BM25. Adding reciprocal rank fusion would improve keyword-exact matching (ticker symbols, product names) in a larger corpus, but adds complexity not justified by this document set size.

### 7. Heuristic-first before every LLM call

The input guardrail, query router, and query enhancer all run a fast keyword heuristic before calling Ollama. Each Ollama call costs 2–5 seconds on local hardware. Heuristics handle the majority of cases (obvious off-topic, known-company queries, simple single-document questions) in microseconds, keeping typical queries to 2–3 LLM calls instead of 4–5. The LLM is only invoked when the heuristic returns "uncertain."

### 8. LLM-as-judge for answer quality

After generation, a separate Ollama call evaluates the answer against the retrieved source chunks and returns a structured verdict: `grounded`, `hallucination_detected`, `relevant`, `confidence`, `issues`. The judge runs as a separate inference pass rather than asking the generator to self-evaluate, reducing self-reporting bias. The verdict maps to a colour-coded badge visible in the UI, so users can see at a glance how much to trust each answer. The judge is toggleable in the sidebar for when latency matters more than verification.

### 9. User confirmation as ground truth for metadata

Auto-extraction covers the happy path (~85% of well-formatted annual reports). Rather than silently using uncertain extractions, the sidebar shows detected company, year, and report type with confidence indicators and edit boxes. Whatever the user confirms becomes the canonical metadata stored in ChromaDB — the system never re-extracts at query time. This design means a low-confidence extraction never silently pollutes retrieval filters while keeping the UI frictionless for the common case where detection is correct.

---

## Component Map

```
PDF files
   │
   ▼
ingestion/pdf_parser.py          ← PyMuPDF (text) + pdfplumber (tables)
   │
   ├──► ingestion/metadata_extractor.py   ← company / year / report_type
   ├──► ingestion/section_detector.py     ← TOC parse + keyword fallback
   └──► ingestion/chunker.py              ← section-aware, sentence-boundary

ingestion/pipeline.py            ← orchestrates parse → detect → chunk → embed → store

retrieval/vector_store.py        ← ChromaDB PersistentClient + Embedder (all-MiniLM-L6-v2)

                        ┌─────────────────────────────────────────────┐
                        │              Query path                      │
                        │                                              │
generation/guardrails.py ◄── input check (heuristic + LLM fallback)   │
retrieval/query_router.py ◄── route decision (heuristic + LLM)        │
retrieval/query_enhancer.py ◄── sub-query decomposition (heuristic + LLM)
retrieval/retriever.py   ◄── filter → vector search → neighbor expand → dedupe
generation/generator.py  ◄── [Source N] prompt + Ollama call
generation/guardrails.py ◄── LLM-as-judge → quality badge
memory/conversation.py   ◄── turn history + known entities
generation/trace.py      ◄── pipeline event recorder
                        └─────────────────────────────────────────────┘

app.py                           ← Streamlit UI (sidebar + chat + audit trail)
```

---

## Key constants (`config/settings.py`)

| Constant | Value | Purpose |
|---|---|---|
| `CHUNK_SIZE_TOKENS` | 500 | Target chunk size (words ≈ tokens) |
| `CHUNK_OVERLAP_TOKENS` | 50 | Overlap between consecutive prose chunks |
| `MIN_CHUNK_TOKENS` | 100 | Min size before merging into previous chunk |
| `TOP_K` | 5 | Vector search results per sub-query |
| `NEIGHBOR_WINDOW` | 1 | Chunks to expand ±1 around each hit |
| `MAX_HISTORY_TURNS` | 5 | Conversation turns sent to LLM |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | 384-dim sentence-transformers model |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Local LLM for generation + classification |
