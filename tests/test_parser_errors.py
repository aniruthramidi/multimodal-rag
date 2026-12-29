import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import main
from src.multimodal_parser import parse_pdf


def test_missing_pdf_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        parse_pdf(tmp_path / "nope.pdf")


def test_non_pdf_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_text("hello, not a pdf")
    with pytest.raises(ValueError, match="Not a PDF"):
        parse_pdf(bad)


def test_cli_reports_corrupt_pdf_without_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.pdf"
    bad.write_text("hello")
    assert main(["--file", str(bad), "--query", "anything"]) == 1
    assert "Error:" in capsys.readouterr().err
