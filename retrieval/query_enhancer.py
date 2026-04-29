"""Query enhancement: complexity classification + sub-query decomposition (Epic 9)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from generation.prompt_templates import ENHANCER_PROMPT, ENHANCER_SYSTEM

if TYPE_CHECKING:
    from generation.llm_client import OllamaClient
    from ingestion.metadata_extractor import DocumentRegistry

_COMPLEXITY_KEYWORDS = {
    "compare", "comparison", "versus", "vs", "trend", "trends",
    "over time", "year on year", "yoy", "growth", "decline",
    "across", "between", "both",
}

# Maps section name → keywords that strongly suggest that section
_SECTION_KEYWORDS: dict[str, list[str]] = {
    "financial_statements": [
        "revenue", "profit", "loss", "earnings", "ebitda", "ebit",
        "net income", "gross margin", "operating income", "balance sheet",
        "cash flow", "income statement", "p&l", "total income",
        "revenue from operations", "turnover", "sales",
        "total assets", "total liabilities", "equity", "debt",
        "eps", "earnings per share", "dividend",
    ],
    "management_discussion": [
        "outlook", "strategy", "management discussion", "md&a",
        "business overview", "performance review", "segment",
        "market share", "competitive", "risk factors",
    ],
    "corporate_governance": [
        "board of directors", "committee", "compliance", "governance",
        "audit committee", "remuneration", "nomination",
    ],
    "esg_sustainability": [
        "esg", "sustainability", "environment", "carbon", "emission",
        "csr", "social responsibility", "green",
    ],
}


@dataclass
class SubQuery:
    question: str
    target_company: str | None = None
    target_year: int | None = None
    target_section: str | None = None


@dataclass
class EnhancedQuery:
    original: str
    complexity: str  # "simple" | "complex"
    sub_queries: list[SubQuery] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Heuristic
# ---------------------------------------------------------------------------

def _infer_section(question: str) -> str | None:
    """Return the most likely section for a question based on keyword matching."""
    q_lower = question.lower()
    best_section: str | None = None
    best_count = 0
    for section, kws in _SECTION_KEYWORDS.items():
        count = sum(1 for kw in kws if kw in q_lower)
        if count > best_count:
            best_count = count
            best_section = section
    return best_section if best_count > 0 else None


def _section_filter_allowed(report_type: str | None) -> bool:
    """Return True only when section filtering should be applied for this doc.

    Annual reports have well-defined sections; transcripts and presentations
    don't, so section filtering would over-constrain retrieval there.
    """
    if report_type is None:
        return True   # unknown → keep current behavior
    return report_type == "annual_report"


def is_obviously_simple(question: str, registry: "DocumentRegistry") -> bool:
    """Return True when a question clearly maps to one document and is not analytical.

    Conditions for True:
    - No complexity keywords in the question
    - Exactly one registry company is mentioned (or none mentioned, but only one in registry)
    - Registry has exactly one company OR question mentions exactly one company
    """
    q_lower = question.lower()

    # Complexity keywords → not simple
    if any(kw in q_lower for kw in _COMPLEXITY_KEYWORDS):
        return False

    companies = registry.get_companies()
    if not companies:
        return False

    mentioned = [c for c in companies if c.lower() in q_lower]

    # More than one company mentioned → complex
    if len(mentioned) > 1:
        return False

    # Exactly one registry company explicitly mentioned in the question
    if len(mentioned) == 1:
        return True

    # Only one company in registry and nothing in the question looks like a
    # different company name (no unknown capitalised multi-word before Ltd/Corp etc.)
    if len(companies) == 1:
        # If question contains a word that matches a legal-entity pattern, it might
        # name a different company — let the LLM decide.  Otherwise, safe to default.
        import re as _re
        foreign_entity = _re.search(
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Limited|Ltd|Corp|Inc|PLC|Bank)\b',
            question,
        )
        if not foreign_entity:
            return True

    # Multiple companies in registry, none mentioned → LLM needed
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def enhance_query(
    question: str,
    registry: "DocumentRegistry",
    history: str = "",
    client: "OllamaClient | None" = None,
) -> EnhancedQuery:
    """Return an EnhancedQuery. Uses heuristic when possible; falls back to LLM."""
    companies = registry.get_companies()
    years = sorted(registry.get_years())

    if is_obviously_simple(question, registry):
        # Build a single SubQuery from heuristic inference
        q_lower = question.lower()
        matched_company = next((c for c in companies if c.lower() in q_lower), None)
        # Single-document registry: default to the only company when not mentioned
        if matched_company is None and len(companies) == 1:
            matched_company = companies[0]

        matched_year: int | None = None
        for y in years:
            if str(y) in question:
                matched_year = y
                break
        # Only infer the registry year when no year number appears in the question
        if matched_year is None and len(years) == 1:
            year_in_q = re.search(r'\b(19|20)\d{2}\b', question)
            if not year_in_q:
                matched_year = years[0]

        inferred_section = _infer_section(question)
        # Gate section filter on report_type — transcripts / presentations
        # don't have reliable section structure.
        if matched_company is not None and matched_year is not None:
            rt = registry.get_report_type(matched_company, matched_year)
            if not _section_filter_allowed(rt):
                inferred_section = None

        return EnhancedQuery(
            original=question,
            complexity="simple",
            sub_queries=[SubQuery(
                question=question,
                target_company=matched_company,
                target_year=matched_year,
                target_section=inferred_section,
            )],
        )

    # LLM path
    if client is None:
        from generation.llm_client import OllamaClient
        client = OllamaClient()

    registry_summary = _build_registry_summary(registry)
    prompt = ENHANCER_PROMPT.format(
        registry_summary=registry_summary,
        history=history or "(none)",
        question=question,
    )
    raw = client.generate_json(prompt, system=ENHANCER_SYSTEM)

    complexity = raw.get("complexity", "simple")
    sub_queries: list[SubQuery] = []
    for sq_raw in raw.get("sub_queries", []):
        company = sq_raw.get("target_company")
        year_val = sq_raw.get("target_year")

        # Validate against registry
        if company is not None and company not in companies:
            company = None
        if year_val is not None:
            try:
                year_val = int(year_val)
            except (TypeError, ValueError):
                year_val = None
            if year_val not in years:
                year_val = None

        sub_queries.append(SubQuery(
            question=sq_raw.get("question", question),
            target_company=company,
            target_year=year_val,
            target_section=sq_raw.get("target_section"),
        ))

    if not sub_queries:
        sub_queries = [SubQuery(question=question)]

    # Single-document fallback: if LLM left company/year as None and there is
    # only one option in the registry, fill it in automatically.
    if len(companies) == 1:
        for sq in sub_queries:
            if sq.target_company is None:
                sq.target_company = companies[0]
    if len(years) == 1:
        for sq in sub_queries:
            if sq.target_year is None:
                sq.target_year = years[0]

    # Gate section filter on report_type — transcripts / presentations don't
    # have reliable section structure, so the section filter would over-constrain.
    for sq in sub_queries:
        if sq.target_company is not None and sq.target_year is not None:
            rt = registry.get_report_type(sq.target_company, sq.target_year)
            if not _section_filter_allowed(rt):
                sq.target_section = None

    return EnhancedQuery(original=question, complexity=complexity, sub_queries=sub_queries)


def _build_registry_summary(registry: "DocumentRegistry") -> str:
    pairs = registry.get_company_year_pairs()
    if not pairs:
        return "(no documents ingested)"
    return ", ".join(f"{c} {y}" for c, y in sorted(pairs))
