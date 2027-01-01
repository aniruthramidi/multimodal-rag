import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multimodal_parser import ExtractedTable, export_table_csv, parse_pdf
from src.table_processor import deterministic_description

SAMPLE = Path(__file__).resolve().parent.parent / "data/sample_docs/annual_report.pdf"


def test_export_table_csv_creates_parent_dirs(tmp_path):
    out = export_table_csv([["Quarter", "Revenue"], ["Q4", "4.8"]],
                           tmp_path / "nested" / "t.csv")
    assert list(csv.reader(out.open()))[-1] == ["Q4", "4.8"]


def test_parsed_table_csv_matches_rows(tmp_path):
    doc = parse_pdf(SAMPLE, image_dir=tmp_path / "img",
                    table_dir=tmp_path / "tbl")
    table = doc.tables[0]
    rows = list(csv.reader(Path(table.csv_path).open()))
    assert rows == table.rows
    assert rows[-1][0] == "Q4"


def test_ragged_table_description_keeps_extra_cells():
    table = ExtractedTable(
        rows=[["Quarter", ""], ["Q4", "4.8", "extra"]], page=1)
    desc = deterministic_description(table)
    assert "Column 2: 4.8" in desc
    assert "Column 3: extra" in desc


def test_empty_table_description_does_not_crash():
    for rows in ([], [[]], [["", " "], ["  ", ""]]):
        desc = deterministic_description(ExtractedTable(rows=rows, page=2))
        assert desc == "Table on page 2 with no readable cells."


def test_table_description_strips_padded_and_blank_cells():
    table = ExtractedTable(
        rows=[[" Quarter ", "Revenue"], [" Q4 ", " 4.8 "], [" ", " "]], page=1)
    desc = deterministic_description(table)
    assert "columns: Quarter, Revenue." in desc
    assert "Quarter: Q4; Revenue: 4.8." in desc
    # The all-blank row contributes no "Quarter: ; Revenue:" noise line.
    assert desc.count("Quarter:") == 1
