"""Epic 9 tests: query router (Stories 9.4–9.5). LLM calls mocked."""
from __future__ import annotations

from unittest.mock import MagicMock


def _registry_with(companies, years):
    from ingestion.metadata_extractor import DocumentRegistry
    reg = DocumentRegistry()
    for c, y in zip(companies, years):
        reg.register({"company": c, "year": y, "source_file": f"{c}_{y}.pdf"})
    return reg


def _fake_client(route: str):
    client = MagicMock()
    client.generate.return_value = route
    return client


# ---------------------------------------------------------------------------
# Story 9.4 — Quick router decides without LLM
# ---------------------------------------------------------------------------

def test_quick_route_empty_history_returns_retrieve() -> None:
    from retrieval.query_router import quick_route

    reg = _registry_with(["acme"], [2024])
    result = quick_route("What was revenue?", history="", registry=reg)
    assert result == "retrieve"


def test_quick_route_known_company_mention_returns_retrieve() -> None:
    from retrieval.query_router import quick_route

    reg = _registry_with(["infosys"], [2024])
    result = quick_route("Tell me about infosys profits", history="", registry=reg)
    assert result == "retrieve"


def test_quick_route_followup_signal_returns_conversational() -> None:
    from retrieval.query_router import quick_route

    reg = _registry_with(["acme"], [2024])
    history = "User: What was revenue?\nAssistant: Revenue was $100M."
    result = quick_route("What about profit?", history=history, registry=reg)
    assert result == "conversational"


def test_quick_route_what_about_is_conversational() -> None:
    from retrieval.query_router import quick_route

    reg = _registry_with(["acme"], [2024])
    history = "User: Tell me about acme.\nAssistant: Acme is great."
    result = quick_route("what about their expenses?", history=history, registry=reg)
    assert result == "conversational"


def test_quick_route_ambiguous_no_history_returns_none() -> None:
    from retrieval.query_router import quick_route

    reg = _registry_with(["acme"], [2024])
    # Pure greeting — heuristic is uncertain
    result = quick_route("hello there", history="", registry=reg)
    assert result is None


# ---------------------------------------------------------------------------
# Story 9.5 — LLM router fallback (mocked)
# ---------------------------------------------------------------------------

def test_llm_router_fallback_retrieve() -> None:
    from retrieval.query_router import route_query

    reg = _registry_with(["acme"], [2024])
    # "hello there" → heuristic returns None → LLM called
    client = _fake_client("retrieve")
    result = route_query("hello there", history="", registry=reg, client=client)

    client.generate.assert_called_once()
    assert result == "retrieve"


def test_llm_router_fallback_conversational() -> None:
    from retrieval.query_router import route_query

    reg = _registry_with(["acme"], [2024])
    client = _fake_client("conversational")
    result = route_query("thanks, that helps", history="", registry=reg, client=client)

    assert result == "conversational"


def test_route_query_skips_llm_when_heuristic_certain() -> None:
    from retrieval.query_router import route_query

    reg = _registry_with(["acme"], [2024])
    client = MagicMock()  # should NOT be called
    result = route_query("What was acme revenue in 2024?", history="", registry=reg, client=client)

    client.generate.assert_not_called()
    assert result == "retrieve"
