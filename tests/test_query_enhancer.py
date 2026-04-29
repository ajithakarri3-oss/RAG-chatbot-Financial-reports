"""Epic 9 tests: query enhancer (Stories 9.1–9.3). LLM calls mocked."""
from __future__ import annotations

import json
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _registry_with(companies: list[str], years: list[int]):
    from ingestion.metadata_extractor import DocumentRegistry
    reg = DocumentRegistry()
    for i, (c, y) in enumerate(zip(companies, years)):
        reg.register({"company": c, "year": y, "source_file": f"{c}_{y}.pdf"})
    return reg


def _fake_client(json_payload: dict):
    """Return a mock OllamaClient whose generate_json returns json_payload."""
    client = MagicMock()
    client.generate_json.return_value = json_payload
    return client


# ---------------------------------------------------------------------------
# Story 9.1 — Heuristic: obviously-simple queries bypass LLM
# ---------------------------------------------------------------------------

def test_is_obviously_simple_single_company_year() -> None:
    from retrieval.query_enhancer import is_obviously_simple

    reg = _registry_with(["infosys"], [2024])
    result = is_obviously_simple("What was infosys revenue in 2024?", reg)
    assert result is True


def test_is_obviously_simple_multi_company_is_complex() -> None:
    from retrieval.query_enhancer import is_obviously_simple

    reg = _registry_with(["infosys", "tcs"], [2024, 2024])
    result = is_obviously_simple("Compare infosys and tcs revenue", reg)
    assert result is False


def test_is_obviously_simple_no_company_match_is_complex() -> None:
    from retrieval.query_enhancer import is_obviously_simple

    # Two companies in registry; neither mentioned → complex (ambiguous)
    reg = _registry_with(["infosys", "tcs"], [2024, 2024])
    result = is_obviously_simple("What was the revenue?", reg)
    assert result is False


def test_is_obviously_simple_trend_keyword_is_complex() -> None:
    from retrieval.query_enhancer import is_obviously_simple

    reg = _registry_with(["infosys"], [2024])
    result = is_obviously_simple("What were the revenue trends for infosys?", reg)
    assert result is False


# ---------------------------------------------------------------------------
# Story 9.2 — LLM enhancer produces valid EnhancedQuery (mocked)
# ---------------------------------------------------------------------------

def test_llm_enhancer_decomposes_complex_query() -> None:
    from retrieval.query_enhancer import enhance_query

    reg = _registry_with(["acme", "zephyr"], [2023, 2024])

    canned = {
        "complexity": "complex",
        "sub_queries": [
            {
                "question": "What was acme revenue in 2023?",
                "target_company": "acme",
                "target_year": 2023,
                "target_section": "financial_statements",
            },
            {
                "question": "What was zephyr revenue in 2024?",
                "target_company": "zephyr",
                "target_year": 2024,
                "target_section": "financial_statements",
            },
        ],
    }
    client = _fake_client(canned)
    result = enhance_query("Compare acme and zephyr revenue", reg, client=client)

    assert result.complexity == "complex"
    assert len(result.sub_queries) == 2
    assert result.sub_queries[0].target_company == "acme"
    assert result.sub_queries[1].target_company == "zephyr"


def test_llm_enhancer_simple_path_skips_llm() -> None:
    """is_obviously_simple → True means no LLM call, single SubQuery built directly."""
    from retrieval.query_enhancer import enhance_query

    reg = _registry_with(["acme"], [2024])
    client = MagicMock()  # should NOT be called

    result = enhance_query("What was acme revenue in 2024?", reg, client=client)

    client.generate_json.assert_not_called()
    assert len(result.sub_queries) == 1
    assert result.complexity == "simple"


# ---------------------------------------------------------------------------
# Story 9.3 — Enhancer validates targets against registry
# ---------------------------------------------------------------------------

def test_enhancer_drops_unknown_company() -> None:
    from retrieval.query_enhancer import enhance_query

    # Two companies in registry so no single-company fallback applies
    reg = _registry_with(["infosys", "tcs"], [2024, 2024])

    canned = {
        "complexity": "simple",
        "sub_queries": [
            {
                "question": "What was mystery corp revenue?",
                "target_company": "mystery_corp",   # not in registry
                "target_year": 2024,
                "target_section": "financial_statements",
            }
        ],
    }
    client = _fake_client(canned)
    result = enhance_query("What was mystery corp revenue?", reg, client=client)

    assert result.sub_queries[0].target_company is None


def test_enhancer_drops_unknown_year() -> None:
    from retrieval.query_enhancer import enhance_query

    reg = _registry_with(["acme"], [2024])

    canned = {
        "complexity": "simple",
        "sub_queries": [
            {
                "question": "What was acme revenue in 1999?",
                "target_company": "acme",
                "target_year": 1999,   # not in registry
                "target_section": "financial_statements",
            }
        ],
    }
    client = _fake_client(canned)
    result = enhance_query("What was acme revenue in 1999?", reg, client=client)

    assert result.sub_queries[0].target_year is None


def test_enhancer_keeps_valid_targets() -> None:
    from retrieval.query_enhancer import enhance_query

    reg = _registry_with(["acme"], [2024])

    canned = {
        "complexity": "simple",
        "sub_queries": [
            {
                "question": "What was acme revenue in 2024?",
                "target_company": "acme",
                "target_year": 2024,
                "target_section": "financial_statements",
            }
        ],
    }
    client = _fake_client(canned)
    result = enhance_query("What was acme revenue in 2024?", reg, client=client)

    sq = result.sub_queries[0]
    assert sq.target_company == "acme"
    assert sq.target_year == 2024
