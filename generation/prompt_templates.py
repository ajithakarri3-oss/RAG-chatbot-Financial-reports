"""All LLM prompt templates in one place. No prompts are inlined elsewhere."""
from __future__ import annotations


# ---------------------------------------------------------------------------
# Query enhancer
# ---------------------------------------------------------------------------

ENHANCER_SYSTEM = (
    "You are a query analysis assistant for a financial document RAG system. "
    "Respond only with valid JSON."
)

ENHANCER_PROMPT = """\
Available documents in the knowledge base:
{registry_summary}

Conversation history (last few turns):
{history}

User question: {question}

Decompose the question into one or more sub-queries. Each sub-query targets a specific \
document (company + year) and section. If the question is simple and targets exactly one \
document, return a single sub-query with complexity="simple". Otherwise complexity="complex".

Return JSON exactly like this:
{{
  "complexity": "simple" | "complex",
  "sub_queries": [
    {{
      "question": "<focused question for this sub-query>",
      "target_company": "<company name from registry, or null>",
      "target_year": <year integer from registry, or null>,
      "target_section": "<section name or null>"
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Query router
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = (
    "You are a query routing assistant. Respond with exactly one word: "
    "either 'retrieve' or 'conversational'."
)

ROUTER_PROMPT = """\
Available documents: {registry_summary}
Conversation history: {history}
User question: {question}

Should this question be answered by retrieving document chunks ('retrieve') \
or by using only the conversation history ('conversational')?
Respond with exactly one word."""


# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------

GUARDRAIL_SYSTEM = (
    "You are a query relevance classifier for a financial document assistant. "
    "Respond with exactly one word: 'relevant' or 'irrelevant'."
)

GUARDRAIL_PROMPT = """\
The assistant can only answer questions about the following financial documents:
{registry_summary}

User question: {question}

Is this question relevant to the available financial documents?
Respond with exactly one word: 'relevant' or 'irrelevant'."""


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are a factual accuracy judge for a financial Q&A system. "
    "Respond only with valid JSON."
)

JUDGE_PROMPT = """\
Question: {question}

Answer given:
{answer}

Source chunks used:
{sources}

Evaluate the answer. Return JSON:
{{
  "grounded": true | false,
  "hallucination_detected": true | false,
  "relevant": true | false,
  "confidence": 0.0-1.0,
  "issues": "<short description of any issues, or empty string>"
}}"""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

GENERATOR_SYSTEM = (
    "You are a financial analyst assistant. Answer questions using only the provided "
    "source chunks. Cite sources as [Source N]. If the answer is not in the sources, "
    "say so explicitly."
)

GENERATOR_PROMPT = """\
Conversation history:
{history}

Source chunks:
{sources}

Question: {question}

Answer the question using only information from the source chunks above. \
Cite each fact with [Source N] where N is the source number."""
