"""Pipeline trace collector for audit trail rendering (Epic 13)."""
from __future__ import annotations


class TraceCollector:
    """Accumulates key/value events from a single query pipeline run."""

    def __init__(self) -> None:
        self._events: dict = {}

    def record(self, key: str, value) -> None:
        self._events[key] = value

    def to_dict(self) -> dict:
        return dict(self._events)

    def reset(self) -> None:
        self._events.clear()

    def summary(self) -> str:
        """One-line human-readable summary for the audit trail."""
        parts = []
        if "route" in self._events:
            parts.append(f"route={self._events['route']}")
        if "chunks_retrieved" in self._events:
            parts.append(f"chunks={self._events['chunks_retrieved']}")
        if "llm_calls" in self._events:
            parts.append(f"llm_calls={self._events['llm_calls']}")
        if "filters" in self._events:
            f = self._events["filters"]
            if isinstance(f, dict):
                parts.append(f"filters={f}")
        return " | ".join(parts) if parts else "(no trace)"
