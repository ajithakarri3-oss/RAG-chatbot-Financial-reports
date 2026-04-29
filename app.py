"""Annual Report RAG Chatbot — Streamlit UI (Epic 13)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from config.settings import CHROMA_PATH, JUDGE_ENABLED_DEFAULT
from generation.generator import format_chunks_for_prompt, generate_answer
from generation.guardrails import input_guardrail, judge_answer, verdict_to_badge
from generation.llm_client import OllamaClient, make_llm_client
from generation.trace import TraceCollector
from ingestion.metadata_extractor import (
    DocumentRegistry,
    extract_metadata,
    normalize_company_name,
)
from ingestion.pipeline import IngestionPipeline
from memory.conversation import ConversationManager
from retrieval.query_enhancer import enhance_query
from retrieval.query_router import route_query
from retrieval.bm25_index import BM25Index, build_from_chroma
from retrieval.retriever import retrieve
from retrieval.vector_store import Embedder, VectorStore

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Chatbot for Financial Reports ",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Reusable chunk-row renderer — used by chat sources, Inspect DB browse, and
# the Last-retrieval panel.
# ---------------------------------------------------------------------------

def _render_chunk_row(chunk_id: str, meta: dict, text: str, full: bool = False) -> None:
    st.markdown(
        f"**{chunk_id}**  \n"
        f"`{meta.get('company','?')}` | "
        f"`{meta.get('year','?')}` | "
        f"`{meta.get('section','?')}` | "
        f"page **{meta.get('page','?')}** | "
        f"idx **{meta.get('chunk_index','?')}** | "
        f"type `{meta.get('chunk_type','?')}`"
    )
    body = text if full else text[:500] + ("…" if len(text) > 500 else "")
    st.text(body)
    st.divider()


# ---------------------------------------------------------------------------
# Session-state initialisation (runs once per session)
# ---------------------------------------------------------------------------

def _init_session() -> None:
    if "embedder" not in st.session_state:
        st.session_state.embedder = Embedder()
    if "store" not in st.session_state:
        st.session_state.store = VectorStore(path=str(CHROMA_PATH))
    if "registry" not in st.session_state:
        st.session_state.registry = DocumentRegistry()
        _rebuild_registry_from_store()
    if "bm25" not in st.session_state:
        st.session_state.bm25 = build_from_chroma(st.session_state.store)
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationManager()
    if "llm_client" not in st.session_state:
        st.session_state.llm_client = None   # set after API key is entered
    if "llm_backend" not in st.session_state:
        st.session_state.llm_backend = "openrouter"
    if "openrouter_api_key" not in st.session_state:
        st.session_state.openrouter_api_key = ""
    if "judge_enabled" not in st.session_state:
        st.session_state.judge_enabled = JUDGE_ENABLED_DEFAULT
    if "pending_uploads" not in st.session_state:
        st.session_state.pending_uploads = {}   # filename → confirmed_metadata dict
    if "last_retrieval" not in st.session_state:
        st.session_state.last_retrieval = None


def _rebuild_registry_from_store() -> None:
    """Populate registry from existing Chroma metadata so ingested docs survive refresh."""
    store: VectorStore = st.session_state.store
    if store.count() == 0:
        return
    try:
        raw = store._collection.get(include=["metadatas"])
        seen: set[str] = set()
        for meta in raw["metadatas"]:
            sf = meta.get("source_file", "")
            if sf and sf not in seen:
                seen.add(sf)
                st.session_state.registry.register({
                    "company": meta.get("company", "unknown"),
                    "year": meta.get("year", 0),
                    "report_type": meta.get("report_type", "annual_report"),
                    "source_file": sf,
                })
    except Exception:
        pass  # store empty or schema mismatch — fine


_init_session()

# ---------------------------------------------------------------------------
# Sidebar — file upload + metadata confirmation + ingest
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📂 Documents")

    uploaded_files = st.file_uploader(
        "Upload report PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uf in uploaded_files:
            fname = uf.name
            if fname not in st.session_state.pending_uploads:
                # Write to a temp file so metadata extraction can run
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name
                try:
                    meta_obj = extract_metadata(tmp_path, display_name=fname)
                except Exception:
                    meta_obj = None

                st.session_state.pending_uploads[fname] = {
                    "tmp_path": tmp_path,
                    "company": meta_obj.company or "" if meta_obj else "",
                    "year": meta_obj.year or 0 if meta_obj else 0,
                    "report_type": meta_obj.report_type or "annual_report" if meta_obj else "annual_report",
                    "source_file": fname,
                    "confidence": meta_obj.confidence if meta_obj else {},
                }

        st.markdown("### Confirm metadata")
        for fname, data in list(st.session_state.pending_uploads.items()):
            with st.expander(fname, expanded=True):
                conf = data.get("confidence", {})
                c_conf = conf.get("company", 0)
                y_conf = conf.get("year", 0)

                company_color = "green" if c_conf >= 0.7 else "orange" if c_conf >= 0.4 else "red"
                year_color = "green" if y_conf >= 0.7 else "orange" if y_conf >= 0.4 else "red"

                st.markdown(
                    f"Company confidence: :{company_color}[{c_conf:.0%}] &nbsp; "
                    f"Year confidence: :{year_color}[{y_conf:.0%}]"
                )

                data["company"] = st.text_input(
                    "Company name", value=data["company"], key=f"company_{fname}"
                )
                data["year"] = st.number_input(
                    "Year", value=int(data["year"]) if data["year"] else 2024,
                    min_value=1990, max_value=2100, step=1, key=f"year_{fname}"
                )
                data["report_type"] = st.selectbox(
                    "Report type",
                    ["annual_report", "investor_presentation", "sustainability_report", "quarterly_report"],
                    index=["annual_report", "investor_presentation", "sustainability_report", "quarterly_report"].index(
                        data["report_type"] if data["report_type"] in
                        ["annual_report", "investor_presentation", "sustainability_report", "quarterly_report"]
                        else "annual_report"
                    ),
                    key=f"rtype_{fname}",
                )

        all_have_company = all(
            d["company"].strip() for d in st.session_state.pending_uploads.values()
        )
        ingest_btn = st.button(
            "Ingest Documents",
            disabled=not all_have_company or not st.session_state.pending_uploads,
        )

        if ingest_btn:
            progress = st.progress(0)
            files = list(st.session_state.pending_uploads.items())
            pipeline = IngestionPipeline(
                store=st.session_state.store,
                embedder=st.session_state.embedder,
            )
            for i, (fname, data) in enumerate(files):
                confirmed = {
                    "company": normalize_company_name(data["company"]),
                    "year": int(data["year"]),
                    "report_type": data["report_type"],
                    "source_file": fname,
                }
                try:
                    count = pipeline.run(data["tmp_path"], confirmed)
                    st.session_state.registry.register(confirmed)
                    st.success(f"✓ {fname}: {count} chunks ingested")
                except Exception as exc:
                    st.error(f"✗ {fname}: {exc}")
                progress.progress((i + 1) / len(files))

            # Rebuild BM25 from Chroma so it reflects the new chunks.
            st.session_state.bm25 = build_from_chroma(st.session_state.store)

            st.session_state.pending_uploads.clear()
            st.rerun()

    # Ingested documents list
    st.markdown("---")
    st.markdown("### Ingested documents")
    pairs = st.session_state.registry.get_company_year_pairs()
    if pairs:
        for company, year in sorted(pairs):
            st.markdown(f"- **{company}** ({year})")
    else:
        st.caption("No documents ingested yet.")

    if pairs:
        if st.button("🗑️ Clear all documents", type="secondary"):
            try:
                st.session_state.store.clear()
                st.session_state.registry = DocumentRegistry()
                st.session_state.bm25 = BM25Index()
                st.session_state.pending_uploads.clear()
                st.session_state.conversation.reset()
                st.success("All documents cleared.")
                st.rerun()
            except Exception as exc:
                st.error(f"Clear failed: {exc}")

    st.markdown("---")
    st.toggle("Enable answer judge", key="judge_enabled")

    # ------------------------------------------------------------------
    # LLM backend selector
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🤖 LLM Backend")

    backend_choice = st.radio(
        "Select backend",
        options=["Cloud (OpenRouter)", "Local (Ollama / qwen2.5)"],
        index=0 if st.session_state.llm_backend == "openrouter" else 1,
        key="backend_radio",
    )
    new_backend = "openrouter" if "OpenRouter" in backend_choice else "ollama"

    api_key_input = ""
    if new_backend == "openrouter":
        api_key_input = st.text_input(
            "OpenRouter API key",
            value=st.session_state.openrouter_api_key,
            type="password",
            placeholder="sk-or-...",
            key="openrouter_key_input",
        )
        st.caption("Get a free key at openrouter.ai")

    apply_backend = st.button("Apply LLM settings")
    if apply_backend:
        try:
            new_client = make_llm_client(
                backend=new_backend,
                api_key=api_key_input if new_backend == "openrouter" else "",
            )
            st.session_state.llm_client = new_client
            st.session_state.llm_backend = new_backend
            st.session_state.openrouter_api_key = api_key_input
            backend_label = "OpenRouter" if new_backend == "openrouter" else "Local Ollama"
            st.success(f"✓ Switched to {backend_label}")
        except ValueError as exc:
            st.error(str(exc))

    # Show current active backend
    if st.session_state.llm_backend == "openrouter":
        if st.session_state.llm_client is not None:
            active = "🌐 OpenRouter — gemini-2.5-pro"
        else:
            active = "⚠️ OpenRouter — API key not set"
    else:
        active = "🟢 Local Ollama"
    st.caption(f"Active: {active}")

    if st.button("Clear Session"):
        st.session_state.conversation.reset()
        st.rerun()

    # ------------------------------------------------------------------
    # Inspect DB
    # ------------------------------------------------------------------
    st.markdown("---")
    with st.expander("🔎 Inspect DB"):
        # ----- Last retrieval (per chat question) -----
        st.markdown("### Last retrieval")
        last = st.session_state.last_retrieval
        if last is None:
            st.caption("No question asked yet.")
        else:
            st.markdown(f"**Question:** {last['question']}")
            for i, f in enumerate(last["filters"], 1):
                st.caption(
                    f"Sub-query {i}: company=`{f['company']}` "
                    f"year=`{f['year']}` section=`{f['section']}` "
                    f"relax_step=`{f['relax_step']}`"
                )
            st.markdown(f"**Chunks retrieved: {len(last['chunks'])}**")
            last_full = st.checkbox("Show full text", key="last_full")
            for c in last["chunks"]:
                _render_chunk_row(
                    c["chunk_id"], c["metadata"], c["text"], full=last_full
                )

        st.markdown("---")
        store: VectorStore = st.session_state.store
        total = store.count()
        st.metric("Total chunks", total)

        if total > 0:
            # Aggregations from a single get()
            try:
                raw_all = store._collection.get(include=["metadatas"])
                metas = raw_all["metadatas"]
            except Exception as exc:
                st.error(f"Read failed: {exc}")
                metas = []

            if metas:
                from collections import Counter

                section_counts = Counter(m.get("section", "?") for m in metas)
                cy_counts = Counter(
                    (m.get("company", "?"), m.get("year", "?")) for m in metas
                )

                st.markdown("**Chunks per (company, year)**")
                for (c, y), n in cy_counts.most_common():
                    st.caption(f"`{c} | {y}` — {n}")

                st.markdown("**Chunks per section**")
                for section, n in section_counts.most_common():
                    st.caption(f"`{section}` — {n}")

            st.markdown("---")
            st.markdown("**Browse chunks**")

            companies = sorted({m.get("company", "?") for m in metas})
            years = sorted({m.get("year", "?") for m in metas})
            sections = sorted({m.get("section", "?") for m in metas})

            f_company = st.selectbox(
                "Company", options=["(any)"] + companies, key="insp_company"
            )
            f_year = st.selectbox(
                "Year", options=["(any)"] + [str(y) for y in years], key="insp_year"
            )
            f_section = st.selectbox(
                "Section", options=["(any)"] + sections, key="insp_section"
            )
            f_page = st.number_input(
                "Page (0 = any)", min_value=0, value=0, step=1, key="insp_page"
            )
            f_limit = st.number_input(
                "Max rows", min_value=1, max_value=100, value=10, step=1, key="insp_limit"
            )
            f_full = st.checkbox("Show full text", key="insp_full")

            if st.button("Run query", key="insp_run"):
                conds = []
                if f_company != "(any)":
                    conds.append({"company": {"$eq": f_company}})
                if f_year != "(any)":
                    conds.append({"year": {"$eq": int(f_year)}})
                if f_section != "(any)":
                    conds.append({"section": {"$eq": f_section}})
                if f_page > 0:
                    conds.append({"page": {"$eq": int(f_page)}})

                where = None
                if len(conds) == 1:
                    where = conds[0]
                elif len(conds) > 1:
                    where = {"$and": conds}

                try:
                    raw = store._collection.get(
                        where=where,
                        include=["documents", "metadatas"],
                        limit=int(f_limit),
                    )
                    ids = raw["ids"]
                    docs = raw["documents"]
                    rmetas = raw["metadatas"]
                    st.success(f"Found {len(ids)} chunk(s)")
                    for cid, doc, meta in zip(ids, docs, rmetas):
                        _render_chunk_row(cid, meta, doc, full=f_full)
                except Exception as exc:
                    st.error(f"Query failed: {exc}")
        else:
            st.caption("Database is empty.")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("📊 AI Chatbot for Financial Reports")

# Display conversation history
for turn in st.session_state.conversation.turns:
    with st.chat_message("user"):
        st.write(turn.question)
    with st.chat_message("assistant"):
        st.write(turn.answer)
        # Re-render badge and sources from stored metadata
        if hasattr(turn, "badge") and turn.badge:
            st.caption(turn.badge)

# Chat input
question = st.chat_input("Ask a question about the ingested documents…")

if question:
    if st.session_state.llm_client is None:
        st.warning("Enter your OpenRouter API key in the sidebar and click **Apply LLM settings** before chatting.")
        st.stop()

    with st.chat_message("user"):
        st.write(question)

    registry: DocumentRegistry = st.session_state.registry
    conversation: ConversationManager = st.session_state.conversation
    store: VectorStore = st.session_state.store
    embedder: Embedder = st.session_state.embedder
    client = st.session_state.llm_client
    trace = TraceCollector()

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):

            # 1. Input guardrail
            if not registry.is_empty():
                ok, rejection = input_guardrail(question, registry, client=client)
                if not ok:
                    st.warning(rejection)
                    st.stop()

            history = conversation.get_history_for_prompt()

            # 2. Route
            if registry.is_empty():
                route = "conversational"
            else:
                route = route_query(question, history=history, registry=registry, client=client)
            trace.record("route", route)

            chunks: list[dict] = []
            if route == "retrieve":
                # 3. Enhance
                enhanced = enhance_query(question, registry, history=history, client=client)
                trace.record("complexity", enhanced.complexity)
                trace.record("sub_queries", len(enhanced.sub_queries))

                # 4. Retrieve (vector + BM25 hybrid via RRF)
                bm25 = st.session_state.bm25
                chunks = retrieve(enhanced.sub_queries, store, embedder, bm25=bm25)
                trace.record("chunks_retrieved", len(chunks))
                trace.record("filters", [
                    {
                        "company": sq.target_company,
                        "year": sq.target_year,
                        "section": sq.target_section,
                        "relax_step": getattr(sq, "_relax_step", "strict"),
                    }
                    for sq in enhanced.sub_queries
                ])
                trace.record("hybrid_breakdown", [
                    getattr(sq, "_hybrid_breakdown", {})
                    for sq in enhanced.sub_queries
                ])

                # Persist this retrieval for the Inspect DB → Last retrieval panel.
                st.session_state.last_retrieval = {
                    "question": question,
                    "filters": [
                        {
                            "company": sq.target_company,
                            "year": sq.target_year,
                            "section": sq.target_section,
                            "relax_step": getattr(sq, "_relax_step", "strict"),
                        }
                        for sq in enhanced.sub_queries
                    ],
                    "chunks": [
                        {
                            "chunk_id": c["chunk_id"],
                            "text": c["text"],
                            "metadata": c["metadata"],
                        }
                        for c in chunks
                    ],
                }

            # 5. Generate
            answer = generate_answer(question, chunks=chunks, history=history, client=client)
            trace.record("llm_calls", 2 if route == "retrieve" else 1)

            # 6. Judge (optional)
            badge = ""
            verdict: dict = {}
            if st.session_state.judge_enabled and chunks:
                verdict = judge_answer(question, answer, chunks, client=client)
                badge = verdict_to_badge(verdict)
                trace.record("judge", verdict)

        # Render answer
        st.write(answer)

        if badge:
            st.caption(badge)

        if chunks:
            with st.expander("📎 Sources"):
                for i, chunk in enumerate(chunks, 1):
                    meta = chunk["metadata"]
                    st.markdown(
                        f"**[Source {i}]** {meta.get('company','?')} | "
                        f"{meta.get('year','?')} | "
                        f"{meta.get('section','?')} | "
                        f"page {meta.get('page','?')}"
                    )
                    st.text(chunk["text"][:400] + ("…" if len(chunk["text"]) > 400 else ""))

        with st.expander("🔍 Pipeline trace"):
            st.json(trace.to_dict())

        # Save turn
        sources_meta = [c["metadata"] for c in chunks]
        conversation.add_turn(question=question, answer=answer, sources=sources_meta)
