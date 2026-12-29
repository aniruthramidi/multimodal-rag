"""Answer generation with modality-aware citations.

With OPENAI_API_KEY set: GPT-4 (configurable) answers from the mixed
context and must cite [Text p.N] / [Image p.N] / [Table p.N].
Without a key: an extractive fallback that quotes the retrieved evidence
with the same citations — no invented content.
"""
from __future__ import annotations

import os

from .vector_index import SearchHit

_LABEL = {"text": "Text", "image": "Image", "table": "Table"}


def citation(hit: SearchHit) -> str:
    return f"[{_LABEL[hit.item.modality]} p.{hit.item.page}]"


def format_context(hits: list[SearchHit]) -> str:
    return "\n\n".join(f"{citation(h)} {h.item.text}" for h in hits)


def _extractive_answer(query: str, hits: list[SearchHit]) -> str:
    if not hits:
        return "No relevant content was found in the document for that question."
    lines = ["Based on the document (extractive answer, no LLM key set):", ""]
    for hit in hits:
        snippet = " ".join(hit.item.text.split())
        if len(snippet) > 600:
            snippet = snippet[:600].rsplit(" ", 1)[0] + "…"
        lines.append(f"- {snippet} {citation(hit)}")
    return "\n".join(lines)


def _openai_answer(query: str, hits: list[SearchHit], model: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the provided context, which mixes text, "
                    "image captions and table descriptions. Cite every claim "
                    "with its source tag exactly as given, e.g. [Text p.2], "
                    "[Image p.3], [Table p.1], so it is clear whether the "
                    "information came from a paragraph, a chart or a table. "
                    "If the context does not contain the answer, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{format_context(hits)}\n\nQuestion: {query}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def generate_answer(
    query: str, hits: list[SearchHit], model: str = "gpt-4"
) -> str:
    if os.environ.get("OPENAI_API_KEY"):
        try:
            answer = _openai_answer(query, hits, model)
            if answer:
                return answer
        except Exception:
            pass
    return _extractive_answer(query, hits)
