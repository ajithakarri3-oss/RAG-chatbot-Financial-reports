"""Epic 12 tests: guardrails (Stories 12.1–12.4). Mandatory per PRD. LLM mocked."""
from __future__ import annotations

from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _registry_with(companies, years):
    from ingestion.metadata_extractor import DocumentRegistry
    reg = DocumentRegistry()
    for c, y in zip(companies, years):
        reg.register({"company": c, "year": y, "source_file": f"{c}_{y}.pdf"})
    return reg


def _fake_client(response: str):
    client = MagicMock()
    client.generate.return_value = response
    client.generate_json.return_value = response  # overridden per test
    return client


# ---------------------------------------------------------------------------
# Story 12.1 — Input heuristic blocks off-topic without LLM
# ---------------------------------------------------------------------------

def test_heuristic_blocks_weather() -> None:
    from generation.guardrails import input_guardrail_heuristic

    ok, msg = input_guardrail_heuristic("What is the weather today?")
    assert ok is False
    assert msg is not None and len(msg) > 0


def test_heuristic_blocks_recipe() -> None:
    from generation.guardrails import input_guardrail_heuristic

    ok, msg = input_guardrail_heuristic("Give me a chocolate cake recipe.")
    assert ok is False


def test_heuristic_blocks_sports() -> None:
    from generation.guardrails import input_guardrail_heuristic

    ok, msg = input_guardrail_heuristic("Who won the cricket world cup?")
    assert ok is False


def test_heuristic_passes_financial_question() -> None:
    from generation.guardrails import input_guardrail_heuristic

    ok, msg = input_guardrail_heuristic("What was the company revenue in 2024?")
    assert ok is True
    assert msg is None


def test_heuristic_uncertain_returns_none_message() -> None:
    """Ambiguous question — heuristic should return True (uncertain = allow through)."""
    from generation.guardrails import input_guardrail_heuristic

    ok, msg = input_guardrail_heuristic("Tell me about the management team.")
    # Heuristic returns True (uncertain) so LLM can decide
    assert ok is True


# ---------------------------------------------------------------------------
# Story 12.2 — Input LLM fallback (mocked)
# ---------------------------------------------------------------------------

def test_llm_fallback_blocks_irrelevant() -> None:
    from generation.guardrails import input_guardrail

    reg = _registry_with(["acme"], [2024])
    client = _fake_client("irrelevant")

    ok, msg = input_guardrail("What is the capital of France?", reg, client=client)

    client.generate.assert_called_once()
    assert ok is False
    assert msg is not None


def test_llm_fallback_allows_relevant() -> None:
    from generation.guardrails import input_guardrail

    reg = _registry_with(["acme"], [2024])
    client = _fake_client("relevant")

    ok, msg = input_guardrail("What was acme profitability?", reg, client=client)

    assert ok is True
    assert msg is None


def test_llm_not_called_for_obvious_offtopic() -> None:
    """Heuristic catches obvious off-topic → LLM skipped."""
    from generation.guardrails import input_guardrail

    reg = _registry_with(["acme"], [2024])
    client = MagicMock()

    ok, msg = input_guardrail("What is today's weather?", reg, client=client)

    client.generate.assert_not_called()
    assert ok is False


def test_llm_not_called_for_obvious_financial() -> None:
    """Heuristic passes financial question → LLM skipped."""
    from generation.guardrails import input_guardrail

    reg = _registry_with(["acme"], [2024])
    client = MagicMock()

    ok, msg = input_guardrail("What was acme revenue in 2024?", reg, client=client)

    client.generate.assert_not_called()
    assert ok is True


# ---------------------------------------------------------------------------
# Story 12.3 — Judge returns valid JSON shape (mocked)
# ---------------------------------------------------------------------------

def test_judge_returns_valid_shape() -> None:
    from generation.guardrails import judge_answer

    canned = {
        "grounded": True,
        "hallucination_detected": False,
        "relevant": True,
        "confidence": 0.92,
        "issues": "",
    }
    client = MagicMock()
    client.generate_json.return_value = canned

    result = judge_answer(
        question="What was revenue?",
        answer="Revenue was $100M [Source 1].",
        chunks=[{"chunk_id": "a_0", "text": "Revenue was $100M.", "metadata": {}}],
        client=client,
    )

    assert set(result.keys()) == {"grounded", "hallucination_detected", "relevant",
                                   "confidence", "issues"}
    assert result["grounded"] is True
    assert result["confidence"] == 0.92


def test_judge_prompt_contains_question_and_answer() -> None:
    from generation.guardrails import judge_answer

    captured = {}

    def fake_generate_json(prompt, system=None):
        captured["prompt"] = prompt
        return {"grounded": True, "hallucination_detected": False,
                "relevant": True, "confidence": 0.9, "issues": ""}

    client = MagicMock()
    client.generate_json.side_effect = fake_generate_json

    judge_answer(
        question="What was profit?",
        answer="Profit was $20M.",
        chunks=[{"chunk_id": "a_0", "text": "Profit was $20M.", "metadata": {}}],
        client=client,
    )

    assert "What was profit?" in captured["prompt"]
    assert "Profit was $20M." in captured["prompt"]


# ---------------------------------------------------------------------------
# Story 12.4 — Badge mapping covers all four cases
# ---------------------------------------------------------------------------

def test_badge_verified() -> None:
    from generation.guardrails import verdict_to_badge

    badge = verdict_to_badge({
        "grounded": True,
        "hallucination_detected": False,
        "relevant": True,
        "confidence": 0.9,
        "issues": "",
    })
    assert "verified" in badge.lower() or "✓" in badge or "green" in badge.lower()


def test_badge_hallucination() -> None:
    from generation.guardrails import verdict_to_badge

    badge = verdict_to_badge({
        "grounded": True,
        "hallucination_detected": True,
        "relevant": True,
        "confidence": 0.4,
        "issues": "unsupported claim",
    })
    assert "hallucination" in badge.lower() or "red" in badge.lower() or "⚠" in badge


def test_badge_not_grounded() -> None:
    from generation.guardrails import verdict_to_badge

    badge = verdict_to_badge({
        "grounded": False,
        "hallucination_detected": False,
        "relevant": True,
        "confidence": 0.3,
        "issues": "not grounded",
    })
    assert "grounded" in badge.lower() or "orange" in badge.lower() or "⚠" in badge


def test_badge_not_relevant() -> None:
    from generation.guardrails import verdict_to_badge

    badge = verdict_to_badge({
        "grounded": False,
        "hallucination_detected": False,
        "relevant": False,
        "confidence": 0.1,
        "issues": "off topic",
    })
    assert "relevant" in badge.lower() or "grey" in badge.lower() or "gray" in badge.lower() or "?" in badge
