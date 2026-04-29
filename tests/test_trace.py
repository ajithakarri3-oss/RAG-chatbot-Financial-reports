"""Epic 13 tests: TraceCollector (Story 13.1)."""
from __future__ import annotations


def test_trace_records_events() -> None:
    from generation.trace import TraceCollector

    tc = TraceCollector()
    tc.record("route", "retrieve")
    tc.record("filters", {"company": "acme", "year": 2024})
    tc.record("chunks_retrieved", 7)

    d = tc.to_dict()
    assert d["route"] == "retrieve"
    assert d["filters"]["company"] == "acme"
    assert d["chunks_retrieved"] == 7


def test_trace_to_dict_empty() -> None:
    from generation.trace import TraceCollector

    tc = TraceCollector()
    assert tc.to_dict() == {}


def test_trace_overwrite_key() -> None:
    from generation.trace import TraceCollector

    tc = TraceCollector()
    tc.record("llm_calls", 1)
    tc.record("llm_calls", 3)
    assert tc.to_dict()["llm_calls"] == 3


def test_trace_reset() -> None:
    from generation.trace import TraceCollector

    tc = TraceCollector()
    tc.record("route", "retrieve")
    tc.reset()
    assert tc.to_dict() == {}


def test_trace_summary_string() -> None:
    from generation.trace import TraceCollector

    tc = TraceCollector()
    tc.record("route", "retrieve")
    tc.record("chunks_searched", 50)
    tc.record("chunks_retrieved", 5)
    tc.record("llm_calls", 2)

    summary = tc.summary()
    assert "retrieve" in summary
    assert "5" in summary
    assert "2" in summary
