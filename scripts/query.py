"""CLI query script for testing the full pipeline without the Streamlit UI.

Usage:
    python -m scripts.query "What was Infosys revenue in FY2024?"
    python -m scripts.query --no-judge "Compare employee count across companies"
"""
from __future__ import annotations

import argparse
import sys
import time

from config.settings import CHROMA_PATH
from generation.generator import format_chunks_for_prompt, generate_answer
from generation.guardrails import input_guardrail, judge_answer, verdict_to_badge
from generation.llm_client import OllamaClient
from generation.trace import TraceCollector
from ingestion.metadata_extractor import DocumentRegistry
from memory.conversation import ConversationManager
from retrieval.bm25_index import build_from_chroma
from retrieval.query_enhancer import enhance_query
from retrieval.query_router import route_query
from retrieval.retriever import retrieve
from retrieval.vector_store import Embedder, VectorStore


def _rebuild_registry(store: VectorStore) -> DocumentRegistry:
    reg = DocumentRegistry()
    if store.count() == 0:
        return reg
    raw = store._collection.get(include=["metadatas"])
    seen: set[str] = set()
    for meta in raw["metadatas"]:
        sf = meta.get("source_file", "")
        if sf and sf not in seen:
            seen.add(sf)
            reg.register({
                "company": meta.get("company", "unknown"),
                "year": meta.get("year", 0),
                "report_type": meta.get("report_type", "annual_report"),
                "source_file": sf,
            })
    return reg


def run_query(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    registry: DocumentRegistry,
    conversation: ConversationManager,
    client: OllamaClient,
    bm25=None,
    judge: bool = True,
) -> None:
    trace = TraceCollector()
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")

    # Guardrail
    if not registry.is_empty():
        ok, msg = input_guardrail(question, registry, client=client)
        if not ok:
            print(f"\n[BLOCKED] {msg}")
            return

    history = conversation.get_history_for_prompt()

    # Route
    route = route_query(question, history=history, registry=registry, client=client)
    trace.record("route", route)
    print(f"Route: {route}")

    chunks: list[dict] = []
    if route == "retrieve":
        enhanced = enhance_query(question, registry, history=history, client=client)
        trace.record("complexity", enhanced.complexity)
        print(f"Complexity: {enhanced.complexity} | Sub-queries: {len(enhanced.sub_queries)}")
        for sq in enhanced.sub_queries:
            print(f"  → {sq.question} (company={sq.target_company}, year={sq.target_year})")

        chunks = retrieve(enhanced.sub_queries, store, embedder, bm25=bm25)
        trace.record("chunks_retrieved", len(chunks))
        print(f"Chunks retrieved: {len(chunks)}")

    # Generate
    answer = generate_answer(question, chunks=chunks, history=history, client=client)

    print(f"\nAnswer:\n{answer}")

    # Citations
    if chunks:
        print(f"\nSources:")
        for i, c in enumerate(chunks, 1):
            m = c["metadata"]
            print(f"  [Source {i}] {m.get('company')} {m.get('year')} | "
                  f"{m.get('section')} | page {m.get('page')}")

    # Judge
    if judge and chunks:
        verdict = judge_answer(question, answer, chunks, client=client)
        badge = verdict_to_badge(verdict)
        print(f"\nQuality: {badge}")
        if verdict.get("issues"):
            print(f"Issues: {verdict['issues']}")

    elapsed = time.time() - t0
    print(f"\n[{elapsed:.1f}s] {trace.summary()}")

    conversation.add_turn(
        question=question,
        answer=answer,
        sources=[c["metadata"] for c in chunks],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query the RAG pipeline from the CLI.")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-judge step")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL mode")
    args = parser.parse_args(argv)

    store = VectorStore(path=str(CHROMA_PATH))
    embedder = Embedder()
    registry = _rebuild_registry(store)
    bm25 = build_from_chroma(store)
    conversation = ConversationManager()
    client = OllamaClient()

    if registry.is_empty():
        print("No documents ingested. Run scripts/ingest.py first.")
        return 1

    print(f"Registry: {registry.get_company_year_pairs()}")

    if args.interactive:
        print("Interactive mode. Type 'quit' to exit, 'reset' to clear history.\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit"):
                break
            if q.lower() == "reset":
                conversation.reset()
                print("[History cleared]")
                continue
            if q:
                run_query(q, store, embedder, registry, conversation, client,
                          bm25=bm25, judge=not args.no_judge)
    elif args.question:
        run_query(args.question, store, embedder, registry, conversation, client,
                  bm25=bm25, judge=not args.no_judge)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
