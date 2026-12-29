import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.query_router import Route, route_query


@pytest.mark.parametrize("query,expected", [
    ("What does the legend on the heatmap mean?", Route.IMAGE),
    ("Describe the scatter plot axes", Route.IMAGE),
    ("What was the average margin?", Route.TABLE),
    ("Which quarter had the highest profit?", Route.TABLE),
    ("Compare the diagram with the revenue table", Route.ALL),
    ("How does password reset work?", Route.TEXT),
])
def test_router_extra_hints(query, expected):
    assert route_query(query) is expected
