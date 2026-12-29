"""Query router: classify a question into TEXT / IMAGE / TABLE / ALL.

Rule-based keyword routing (deterministic, testable, no API key needed).
If a question mentions both a figure and numbers, or asks for a summary,
it routes to ALL indexes.
"""
from __future__ import annotations

import re
from enum import Enum


class Route(Enum):
    TEXT = "TEXT"
    IMAGE = "IMAGE"
    TABLE = "TABLE"
    ALL = "ALL"

    @property
    def modalities(self) -> list[str]:
        if self is Route.ALL:
            return ["text", "image", "table"]
        return [self.value.lower()]


_IMAGE_HINTS = [
    "diagram", "flowchart", "chart", "figure", "image", "picture", "photo",
    "graph", "plot", "illustration", "screenshot", "architecture diagram",
    "shown in", "look like", "axis", "axes", "legend", "heatmap",
    "scatter", "visual", "drawing",
]
_TABLE_HINTS = [
    "table", "revenue", "sales", "quarter", "q1", "q2", "q3", "q4",
    "how much", "how many", "percentage", "percent", "growth", "total",
    "figures", "numbers", "row", "column", "year-over-year", "yoy",
    "median", "average", "minimum", "maximum", "highest",
    "lowest", "margin", "profit", "cost", "price", "share",
]
_ALL_HINTS = [
    "summarise", "summarize", "summary", "key findings", "overview",
    "everything", "overall", "main points", "all the",
]


def _contains(query: str, hints: list[str]) -> bool:
    return any(
        re.search(rf"\b{re.escape(hint)}\b", query) for hint in hints
    )


def route_query(query: str) -> Route:
    q = query.lower()
    if _contains(q, _ALL_HINTS):
        return Route.ALL
    image = _contains(q, _IMAGE_HINTS)
    table = _contains(q, _TABLE_HINTS)
    if image and table:
        return Route.ALL
    if image:
        return Route.IMAGE
    if table:
        return Route.TABLE
    return Route.TEXT
