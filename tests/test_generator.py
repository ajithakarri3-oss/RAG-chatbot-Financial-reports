"""Epic 11 tests: answer generation (Stories 11.1–11.2). LLM mocked."""
from __future__ import annotations

from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(chunk_id: str, text: str, company: str = "acme",
                 year: int = 2024, section: str = "financial_statements",
                 page: int = 1) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "company": company,
            "year": year,
            "section": section,
            "chunk_type": "prose",
            "page": page,
            "chunk_index": 0,
            "source_file": f"{company}_{year}.pdf",
        },
    }


# ---------------------------------------------------------------------------
# Story 11.1 — Chunk formatting for prompt
# ---------------------------------------------------------------------------

def test_format_chunks_source_labels() -> None:
    from generation.generator import format_chunks_for_prompt

    chunks = [
        _make_result("a_0", "Revenue was $100M.", page=5),
        _make_result("a_1", "Profit was $20M.", page=6),
    ]
    formatted = format_chunks_for_prompt(chunks)

    assert "[Source 1]" in formatted
    assert "[Source 2]" in formatted
    assert "Revenue was $100M." in formatted
    assert "Profit was $20M." in formatted


def test_format_chunks_includes_metadata_header() -> None:
    from generation.generator import format_chunks_for_prompt

    chunks = [_make_result("a_0", "Some text.", company="zephyr", year=2023,
                           section="auditor_report", page=42)]
    formatted = format_chunks_for_prompt(chunks)

    assert "zephyr" in formatted.lower()
    assert "2023" in formatted
    assert "auditor_report" in formatted or "auditor" in formatted
    assert "42" in formatted  # page number


def test_format_chunks_empty_returns_empty() -> None:
    from generation.generator import format_chunks_for_prompt

    assert format_chunks_for_prompt([]) == ""


def test_format_chunks_sequential_numbering() -> None:
    from generation.generator import format_chunks_for_prompt

    chunks = [_make_result(f"a_{i}", f"Text {i}.") for i in range(5)]
    formatted = format_chunks_for_prompt(chunks)

    for n in range(1, 6):
        assert f"[Source {n}]" in formatted


# ---------------------------------------------------------------------------
# Story 11.2 — Generator invokes LLM with full prompt (mocked)
# ---------------------------------------------------------------------------

def test_generator_returns_llm_answer() -> None:
    from generation.generator import generate_answer

    chunks = [_make_result("a_0", "Revenue was $100M.")]
    client = MagicMock()
    client.generate.return_value = "Revenue was $100M [Source 1]."

    answer = generate_answer(
        question="What was revenue?",
        chunks=chunks,
        history="",
        client=client,
    )

    assert answer == "Revenue was $100M [Source 1]."
    client.generate.assert_called_once()


def test_generator_prompt_contains_question_and_chunks() -> None:
    from generation.generator import generate_answer

    chunks = [_make_result("a_0", "Net profit margin was 18%.")]
    captured_prompt = {}

    def fake_generate(prompt, system=None):
        captured_prompt["prompt"] = prompt
        captured_prompt["system"] = system
        return "Profit margin was 18% [Source 1]."

    client = MagicMock()
    client.generate.side_effect = fake_generate

    generate_answer(
        question="What was the profit margin?",
        chunks=chunks,
        history="",
        client=client,
    )

    assert "What was the profit margin?" in captured_prompt["prompt"]
    assert "Net profit margin was 18%." in captured_prompt["prompt"]
    assert captured_prompt["system"] is not None


def test_generator_includes_history_in_prompt() -> None:
    from generation.generator import generate_answer

    chunks = [_make_result("a_0", "EBITDA was $50M.")]
    captured = {}

    def fake_generate(prompt, system=None):
        captured["prompt"] = prompt
        return "EBITDA was $50M [Source 1]."

    client = MagicMock()
    client.generate.side_effect = fake_generate

    history = "User: What was revenue?\nAssistant: Revenue was $100M."
    generate_answer("What about EBITDA?", chunks=chunks, history=history, client=client)

    assert "What was revenue?" in captured["prompt"]


def test_generator_handles_empty_chunks() -> None:
    from generation.generator import generate_answer

    client = MagicMock()
    client.generate.return_value = "I could not find relevant information."

    answer = generate_answer("What was revenue?", chunks=[], history="", client=client)
    assert isinstance(answer, str)
    assert len(answer) > 0
