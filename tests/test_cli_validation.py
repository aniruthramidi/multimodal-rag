import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import build_parser, main

SAMPLE = str(Path(__file__).resolve().parent.parent
             / "data/sample_docs/annual_report.pdf")


@pytest.mark.parametrize("value", ["0", "21", "-1", "abc"])
def test_top_k_is_validated(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--file", SAMPLE, "--top-k", value])


def test_blank_query_is_rejected():
    with pytest.raises(SystemExit):
        main(["--file", SAMPLE, "--query", "   "])


def test_model_name_with_spaces_is_rejected():
    with pytest.raises(SystemExit):
        main(["--file", SAMPLE, "--query", "revenue?", "--model", "gpt 4"])
