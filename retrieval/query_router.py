"""Query routing: heuristic-first, LLM fallback (Epic 9)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from generation.prompt_templates import ROUTER_PROMPT, ROUTER_SYSTEM
from retrieval.query_enhancer import _build_registry_summary

if TYPE_CHECKING:
    from generation.llm_client import OllamaClient
    from ingestion.metadata_extractor import DocumentRegistry

_FOLLOWUP_SIGNALS = {
    "what about", "and what", "how about", "tell me more",
    "also", "additionally", "furthermore", "same for",
    "compare that", "versus", "vs",
}

_FINANCIAL_KEYWORDS = {
    "revenue", "profit", "loss", "income", "earnings", "margin",
    "expense", "cost", "asset", "liability", "equity", "cashflow",
    "ebitda", "segment", "quarter", "annual", "fiscal", "report",
    "growth", "decline", "dividend", "investment", "balance sheet",
    "financial", "statement", "turnover", "sales",
}


def quick_route(
    question: str,
    history: str,
    registry: "DocumentRegistry",
) -> str | None:
    """Heuristic router. Returns 'retrieve', 'conversational', or None (uncertain).

    Rules (in priority order):
    1. Question mentions a known company → retrieve
    2. History is non-empty AND question starts with a follow-up signal → conversational
    3. No history → retrieve
    4. Otherwise → None (LLM decides)
    """
    q_lower = question.lower()

    # Known company mentioned → always retrieve
    companies = registry.get_companies()
    if any(c.lower() in q_lower for c in companies):
        return "retrieve"

    # Follow-up signals + non-empty history → conversational
    if history.strip():
        if any(signal in q_lower for signal in _FOLLOWUP_SIGNALS):
            return "conversational"
        # If no company mentioned and history exists, it might be a follow-up
        # Only mark conversational when signal is explicit; otherwise uncertain
        return None

    # No history — retrieve if it looks like a financial question, else uncertain
    if any(kw in q_lower for kw in _FINANCIAL_KEYWORDS):
        return "retrieve"

    return None


def route_query(
    question: str,
    history: str,
    registry: "DocumentRegistry",
    client: "OllamaClient | None" = None,
) -> str:
    """Route a question. Uses heuristic; falls back to LLM when uncertain."""
    decision = quick_route(question, history, registry)
    if decision is not None:
        return decision

    # LLM fallback
    if client is None:
        from generation.llm_client import OllamaClient
        client = OllamaClient()

    registry_summary = _build_registry_summary(registry)
    prompt = ROUTER_PROMPT.format(
        registry_summary=registry_summary,
        history=history or "(none)",
        question=question,
    )
    raw = client.generate(prompt, system=ROUTER_SYSTEM).strip().lower()

    if "conversational" in raw:
        return "conversational"
    return "retrieve"
