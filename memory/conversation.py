"""Conversation history manager (Epic 8, Story 8.1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config.settings import MAX_HISTORY_TURNS


@dataclass
class Turn:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)


class ConversationManager:
    """Tracks conversation turns and known entities for multi-turn context."""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS) -> None:
        self._max_turns = max_turns
        self._turns: list[Turn] = []

    def add_turn(
        self,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
    ) -> None:
        self._turns.append(Turn(question=question, answer=answer, sources=sources or []))

    def get_history_for_prompt(self, max_turns: int | None = None) -> str:
        """Return the last N turns formatted as a plain-text dialogue block."""
        n = max_turns if max_turns is not None else self._max_turns
        recent = self._turns[-n:] if n > 0 else []
        if not recent:
            return ""
        lines: list[str] = []
        for turn in recent:
            lines.append(f"User: {turn.question}")
            lines.append(f"Assistant: {turn.answer}")
        return "\n".join(lines)

    def get_known_entities(self) -> dict[str, set]:
        """Return sets of companies and years seen in source metadata."""
        companies: set[str] = set()
        years: set[int] = set()
        for turn in self._turns:
            for src in turn.sources:
                if src.get("company"):
                    companies.add(src["company"])
                if src.get("year"):
                    years.add(int(src["year"]))
        return {"companies": companies, "years": years}

    def reset(self) -> None:
        self._turns.clear()

    @property
    def turns(self) -> list[Turn]:
        return list(self._turns)
