"""LLM client wrappers. All generation calls go through a client instance.

Two backends are supported:
  - OllamaClient   — local Ollama (qwen2.5:7b by default)
  - OpenRouterClient — cloud API via openrouter.ai (requires API key)

Both expose the same interface: generate() and generate_json().
"""
from __future__ import annotations

import json
import logging
import re

import requests

import ollama

from config.settings import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    OPENROUTER_API_URL,
    OPENROUTER_DEFAULT_MODEL,
)

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Shared JSON parser
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    """Parse JSON from raw LLM output, stripping markdown fences if present."""
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    start = next((i for i, c in enumerate(text) if c in "{["), None)
    if start is not None:
        text = text[start:]
    return json.loads(text)


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

class OllamaClient:
    """Thin wrapper around ollama.chat with JSON retry logic."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        host: str = OLLAMA_HOST,
        timeout: int = OLLAMA_TIMEOUT_SECONDS,
    ) -> None:
        self._model = model
        self._host = host
        self._timeout = timeout

    def _raw_generate(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        client = ollama.Client(host=self._host)
        response = client.chat(
            model=self._model,
            messages=messages,
            options={"num_predict": 2048},
        )
        return response["message"]["content"]

    def generate(self, prompt: str, system: str | None = None) -> str:
        return self._raw_generate(prompt, system=system)

    def generate_json(self, prompt: str, system: str | None = None) -> dict:
        """Return a parsed JSON dict. Retries once on parse failure."""
        for attempt in range(2):
            raw = self._raw_generate(prompt, system=system)
            try:
                return _extract_json(raw)
            except (json.JSONDecodeError, ValueError, StopIteration) as exc:
                logger.warning("JSON parse failed (attempt %d): %s", attempt + 1, exc)
        raise ValueError(f"JSON parse failed after 2 attempts. Last response: {raw!r}")


# ---------------------------------------------------------------------------
# OpenRouter (cloud)
# ---------------------------------------------------------------------------

class OpenRouterClient:
    """Cloud LLM via openrouter.ai. Same interface as OllamaClient."""

    def __init__(
        self,
        api_key: str,
        model: str = OPENROUTER_DEFAULT_MODEL,
        timeout: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("OpenRouter API key must not be empty.")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def _raw_generate(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/annual-report-chatbot",
            "X-Title": "Annual Report RAG Chatbot",
        }
        body = {
            "model": self._model,
            "messages": messages,
            "max_tokens": 2048,
        }
        resp = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=body,
            timeout=self._timeout,
        )
        if not resp.ok:
            # Surface OpenRouter's actual error body (key invalid / no credits /
            # unknown model / rate-limited) instead of a bare HTTPError.
            try:
                detail = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(
                f"OpenRouter {resp.status_code}: {detail} "
                f"(model={self._model})"
            )
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def generate(self, prompt: str, system: str | None = None) -> str:
        return self._raw_generate(prompt, system=system)

    def generate_json(self, prompt: str, system: str | None = None) -> dict:
        """Return a parsed JSON dict. Retries once on parse failure."""
        for attempt in range(2):
            raw = self._raw_generate(prompt, system=system)
            try:
                return _extract_json(raw)
            except (json.JSONDecodeError, ValueError, StopIteration) as exc:
                logger.warning("JSON parse failed (attempt %d): %s", attempt + 1, exc)
        raise ValueError(f"JSON parse failed after 2 attempts. Last response: {raw!r}")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_llm_client(
    backend: str = "ollama",
    api_key: str = "",
    model: str | None = None,
) -> OllamaClient | OpenRouterClient:
    """Return the appropriate client instance.

    backend: "ollama" | "openrouter"
    api_key: required when backend="openrouter"
    model:   optional override; uses default for the selected backend if None
    """
    if backend == "openrouter":
        return OpenRouterClient(
            api_key=api_key,
            model=model or OPENROUTER_DEFAULT_MODEL,
        )
    return OllamaClient(model=model or OLLAMA_MODEL)
