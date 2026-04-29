"""Input guardrail + LLM-as-judge + badge mapping (Epic 12)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from generation.prompt_templates import (
    GUARDRAIL_PROMPT,
    GUARDRAIL_SYSTEM,
    JUDGE_PROMPT,
    JUDGE_SYSTEM,
)
from retrieval.query_enhancer import _build_registry_summary

if TYPE_CHECKING:
    from generation.llm_client import OllamaClient
    from ingestion.metadata_extractor import DocumentRegistry


# ---------------------------------------------------------------------------
# Off-topic keyword lists
# ---------------------------------------------------------------------------

_OFFTOPIC_KEYWORDS = {
    "weather", "forecast", "temperature", "rain", "sunny", "climate",
    "recipe", "ingredient", "cook", "bake", "meal", "food", "dish",
    "cricket", "football", "soccer", "sports", "match", "tournament",
    "movie", "film", "actor", "actress", "celebrity", "song", "music",
    "joke", "poem", "story", "novel",
}

_FINANCIAL_KEYWORDS = {
    "revenue", "profit", "loss", "income", "earnings", "margin",
    "expense", "cost", "asset", "liability", "equity", "cashflow",
    "ebitda", "segment", "quarter", "annual", "fiscal", "report",
    "growth", "decline", "dividend", "investment", "balance sheet",
    "financial", "statement", "turnover", "sales", "company", "board",
    "director", "shareholder", "auditor", "governance", "management",
    "performance", "result", "outlook", "risk", "strategy",
}


# ---------------------------------------------------------------------------
# Story 12.1 — Heuristic (no LLM)
# ---------------------------------------------------------------------------

def input_guardrail_heuristic(question: str) -> tuple[bool, str | None]:
    """Fast keyword check. Returns (allowed, rejection_message).

    Returns (False, msg) for obvious off-topic, (True, None) otherwise.
    True means "allow" or "uncertain" — LLM decides in the latter case.
    """
    q_lower = question.lower()

    if any(kw in q_lower for kw in _OFFTOPIC_KEYWORDS):
        return False, (
            "I can only answer questions about the ingested financial documents. "
            "Your question appears to be off-topic."
        )

    return True, None


# ---------------------------------------------------------------------------
# Story 12.2 — Full guardrail with LLM fallback
# ---------------------------------------------------------------------------

def input_guardrail(
    question: str,
    registry: "DocumentRegistry",
    client: "OllamaClient | None" = None,
) -> tuple[bool, str | None]:
    """Gate the question. Returns (allowed, rejection_message_or_None).

    1. Heuristic first — catches obvious off-topic immediately.
    2. If the question clearly contains financial keywords, allow without LLM.
    3. Otherwise call the LLM classifier.
    """
    # Step 1: obvious off-topic
    ok, msg = input_guardrail_heuristic(question)
    if not ok:
        return False, msg

    # Step 2: obvious financial → allow
    q_lower = question.lower()
    if any(kw in q_lower for kw in _FINANCIAL_KEYWORDS):
        return True, None

    # Step 3: LLM fallback for ambiguous cases
    if client is None:
        from generation.llm_client import OllamaClient
        client = OllamaClient()

    registry_summary = _build_registry_summary(registry)
    prompt = GUARDRAIL_PROMPT.format(
        registry_summary=registry_summary,
        question=question,
    )
    raw = client.generate(prompt, system=GUARDRAIL_SYSTEM).strip().lower()

    if "irrelevant" in raw:
        companies = registry.get_companies()
        return False, (
            f"I can only answer questions about these documents: "
            f"{', '.join(companies) or 'none ingested'}. "
            "Please ask a relevant financial question."
        )

    return True, None


# ---------------------------------------------------------------------------
# Story 12.3 — LLM-as-judge
# ---------------------------------------------------------------------------

def judge_answer(
    question: str,
    answer: str,
    chunks: list[dict],
    client: "OllamaClient | None" = None,
) -> dict:
    """Evaluate answer quality. Returns a verdict dict with 5 keys."""
    if client is None:
        from generation.llm_client import OllamaClient
        client = OllamaClient()

    sources_text = "\n\n".join(
        f"[Source {i+1}] {c.get('text', '')}" for i, c in enumerate(chunks)
    )
    prompt = JUDGE_PROMPT.format(
        question=question,
        answer=answer,
        sources=sources_text or "(none)",
    )

    raw = client.generate_json(prompt, system=JUDGE_SYSTEM)

    # Normalise — ensure all 5 keys exist with safe defaults
    return {
        "grounded": bool(raw.get("grounded", False)),
        "hallucination_detected": bool(raw.get("hallucination_detected", False)),
        "relevant": bool(raw.get("relevant", True)),
        "confidence": float(raw.get("confidence", 0.5)),
        "issues": str(raw.get("issues", "")),
    }


# ---------------------------------------------------------------------------
# Story 12.4 — Badge mapping
# ---------------------------------------------------------------------------

def verdict_to_badge(verdict: dict) -> str:
    """Map a judge verdict dict to a human-readable quality badge string."""
    if not verdict.get("relevant", True):
        return "? Not Relevant (grey)"
    if verdict.get("hallucination_detected", False):
        return "⚠ Hallucination Detected (red)"
    if not verdict.get("grounded", True):
        return "⚠ Not Grounded (orange)"
    return "✓ Verified (green)"
