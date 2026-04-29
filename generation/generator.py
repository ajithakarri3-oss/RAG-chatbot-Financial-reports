"""Answer generation with [Source N] citations (Epic 11)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from generation.prompt_templates import GENERATOR_PROMPT, GENERATOR_SYSTEM

if TYPE_CHECKING:
    from generation.llm_client import OllamaClient


def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """Format retrieved chunks as numbered [Source N] blocks for the LLM prompt."""
    if not chunks:
        return ""

    parts: list[str] = []
    for n, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        header = (
            f"[Source {n}] "
            f"{meta.get('company', 'unknown')} | "
            f"{meta.get('year', '?')} | "
            f"{meta.get('section', 'unknown')} | "
            f"page {meta.get('page', '?')}"
        )
        parts.append(f"{header}\n{chunk['text']}")

    return "\n\n".join(parts)


def generate_answer(
    question: str,
    chunks: list[dict],
    history: str = "",
    client: "OllamaClient | None" = None,
) -> str:
    """Generate a cited answer from retrieved chunks.

    Returns the LLM response string (contains [Source N] citations).
    """
    if client is None:
        from generation.llm_client import OllamaClient
        client = OllamaClient()

    sources_text = format_chunks_for_prompt(chunks)
    if not sources_text:
        sources_text = "(no source chunks available)"

    prompt = GENERATOR_PROMPT.format(
        history=history or "(none)",
        sources=sources_text,
        question=question,
    )

    return client.generate(prompt, system=GENERATOR_SYSTEM)
