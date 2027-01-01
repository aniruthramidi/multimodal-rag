"""Turn extracted tables into searchable prose.

With OPENAI_API_KEY set: an LLM writes the description.
Without a key: deterministic prose generated from the header + rows, e.g.
"Quarter: Q4; Revenue (USD millions): 4.8; ..." — every value stays
verbatim, so numeric questions still retrieve the right table.
"""
from __future__ import annotations

import os

from .multimodal_parser import ExtractedTable


def deterministic_description(table: ExtractedTable) -> str:
    # Normalise whitespace up front: whitespace-only cells are empty, and
    # padded values should not leak padding into the indexed prose.
    rows = [[cell.strip() for cell in row] for row in table.rows]
    if not any(any(row) for row in rows):
        # An empty / all-blank extraction must not crash indexing
        # (rows[0] on []) or produce a header with no columns.
        return f"Table on page {table.page} with no readable cells."
    header = [cell or f"Column {i + 1}" for i, cell in enumerate(rows[0])]
    lines = [
        f"Table on page {table.page} with columns: {', '.join(header)}."
    ]
    for row in rows[1:]:
        cells = [
            f"{header[i] if i < len(header) else f'Column {i + 1}'}: {cell}"
            for i, cell in enumerate(row)
            if cell
        ]
        if cells:
            lines.append("; ".join(cells) + ".")
    return " ".join(lines)


def _openai_description(table: ExtractedTable, model: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    grid = "\n".join(" | ".join(row) for row in table.rows)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Describe this table as prose for search indexing. Keep every "
                    "number and label verbatim, name the columns, and state the "
                    f"main trend.\n\n{grid}"
                ),
            }
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def describe_table(table: ExtractedTable, model: str = "gpt-4o-mini") -> str:
    if os.environ.get("OPENAI_API_KEY"):
        try:
            desc = _openai_description(table, model)
            if desc:
                # Keep the verbatim rows too: exact numbers must stay searchable.
                return desc + " " + deterministic_description(table)
        except Exception:
            pass
    return deterministic_description(table)
