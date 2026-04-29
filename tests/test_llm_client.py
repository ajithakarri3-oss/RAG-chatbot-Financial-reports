"""Epic 8 tests: OllamaClient (Story 8.2). LLM calls are fully mocked."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_client():
    from generation.llm_client import OllamaClient
    return OllamaClient()


def _mock_response(content: str):
    """Return the dict structure ollama.chat() returns."""
    return {"message": {"content": content}}


# ---------------------------------------------------------------------------
# Story 8.2 — OllamaClient generate and generate_json
# ---------------------------------------------------------------------------

def test_generate_returns_string() -> None:
    client = _make_client()
    with patch.object(client, "_raw_generate", return_value="hello world"):
        result = client.generate("say hello")
    assert result == "hello world"


def test_generate_passes_system_prompt() -> None:
    client = _make_client()
    captured = {}

    def fake_raw(prompt, system=None):
        captured["system"] = system
        return "ok"

    with patch.object(client, "_raw_generate", side_effect=fake_raw):
        client.generate("q", system="you are helpful")

    assert captured["system"] == "you are helpful"


def test_generate_json_parses_valid_json() -> None:
    client = _make_client()
    payload = {"company": "acme", "year": 2024}
    with patch.object(client, "_raw_generate", return_value=json.dumps(payload)):
        result = client.generate_json("give me json")
    assert result == payload


def test_generate_json_retries_once_on_bad_json() -> None:
    """First call returns garbage, second call returns valid JSON."""
    client = _make_client()
    good = json.dumps({"ok": True})
    call_count = {"n": 0}

    def flaky(prompt, system=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return "not json at all!!!"
        return good

    with patch.object(client, "_raw_generate", side_effect=flaky):
        result = client.generate_json("give me json")

    assert result == {"ok": True}
    assert call_count["n"] == 2


def test_generate_json_raises_after_two_failures() -> None:
    """Two consecutive bad JSON responses → ValueError raised."""
    import pytest
    client = _make_client()

    with patch.object(client, "_raw_generate", return_value="bad json"):
        with pytest.raises(ValueError, match="JSON"):
            client.generate_json("give me json")


def test_generate_json_extracts_from_markdown_fence() -> None:
    """LLM wraps JSON in ```json ... ``` — client strips the fence."""
    client = _make_client()
    payload = {"key": "value"}
    fenced = f"```json\n{json.dumps(payload)}\n```"

    with patch.object(client, "_raw_generate", return_value=fenced):
        result = client.generate_json("give me json")

    assert result == payload
