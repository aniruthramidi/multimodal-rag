"""Parse a PDF into text blocks, tables and images with pdfplumber.

Images are cropped out of the rendered page (pdfplumber's ``to_image``,
backed by pypdfium2) and saved as PNGs. Each image keeps the text found
directly above/below it on the page (usually its caption) so the offline
caption fallback has something real to work with. Tables are also written
to CSV under ``data/extracted/tables/``.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class TextBlock:
    text: str
    page: int


@dataclass
class ExtractedTable:
    rows: list[list[str]]
    page: int
    csv_path: str | None = None


@dataclass
class ExtractedImage:
    path: str
    page: int
    width: float
    height: float
    surrounding_text: str = ""


@dataclass
class ParsedDocument:
    source: str
    text_blocks: list[TextBlock] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)


def export_table_csv(rows: list[list[str]], csv_path: str | Path) -> Path:
    """Write extracted table rows to CSV, creating parent directories."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    return path


def _split_long_paragraph(
    para: str, max_chars: int, overlap: int
) -> list[str]:
    """Split one over-long paragraph, breaking on word boundaries.

    Consecutive chunks share roughly ``overlap`` characters so a sentence
    straddling a boundary is still retrievable whole from one chunk. A
    single word longer than ``max_chars`` (a URL, a hash) is hard-split.
    """
    chunks: list[str] = []
    start = 0
    while start < len(para):
        end = min(start + max_chars, len(para))
        if end < len(para):
            cut = max(para.rfind(ch, start, end) for ch in " \n\t")
            if cut > start:
                end = cut
        chunk = para[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(para):
            break
        # Step back by the overlap, then to the start of that word so the
        # next chunk does not begin mid-word.
        nxt = max(start + 1, end - overlap)
        boundary = max(para.rfind(ch, start, nxt) for ch in " \n\t")
        if boundary >= start:
            nxt = boundary + 1
        start = nxt if nxt > start else end
        while start < len(para) and para[start].isspace():
            start += 1
    return chunks


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Split page text into overlapping chunks on paragraph boundaries."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()] if text.strip() else []
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > max_chars:
                chunks.extend(_split_long_paragraph(para, max_chars, overlap))
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks


def _surrounding_text(page, image: dict, band: float = 60.0) -> str:
    """Words in a horizontal band just above/below the image bbox."""
    try:
        words = page.extract_words() or []
    except Exception:
        return ""
    top, bottom = image["top"], image["bottom"]
    picked = [
        w["text"]
        for w in words
        if (top - band <= w["bottom"] <= top + 4)
        or (bottom - 4 <= w["top"] <= bottom + band)
    ]
    return " ".join(picked).strip()


def parse_pdf(
    pdf_path: str | Path,
    image_dir: str | Path = "data/extracted/images",
    table_dir: str | Path = "data/extracted/tables",
    extract_images: bool = True,
    extract_tables: bool = True,
) -> ParsedDocument:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"PDF path is not a file: {pdf_path}")
    with pdf_path.open("rb") as fh:
        if not fh.read(5).startswith(b"%PDF-"):
            raise ValueError(f"Not a PDF file (missing %PDF- header): {pdf_path}")
    image_dir, table_dir = Path(image_dir), Path(table_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    doc = ParsedDocument(source=str(pdf_path))
    stem = pdf_path.stem

    try:
        pdf_context = pdfplumber.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Could not open PDF {pdf_path}: {exc}") from exc
    with pdf_context as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for chunk in chunk_text(text):
                doc.text_blocks.append(TextBlock(text=chunk, page=page_no))

            if extract_tables:
                for t_idx, raw in enumerate(page.extract_tables() or []):
                    rows = [
                        [(cell or "").strip() for cell in row]
                        for row in raw
                        if any((cell or "").strip() for cell in row)
                    ]
                    if len(rows) < 2:
                        continue
                    csv_path = export_table_csv(
                        rows, table_dir / f"{stem}-p{page_no}-table{t_idx}.csv"
                    )
                    doc.tables.append(
                        ExtractedTable(rows=rows, page=page_no, csv_path=str(csv_path))
                    )

            if extract_images:
                for i_idx, image in enumerate(page.images or []):
                    width = float(image["x1"] - image["x0"])
                    height = float(image["bottom"] - image["top"])
                    if width < 40 or height < 40:  # skip logos / rules / icons
                        continue
                    out = image_dir / f"{stem}-p{page_no}-img{i_idx}.png"
                    try:
                        crop = page.crop(
                            (image["x0"], image["top"], image["x1"], image["bottom"])
                        )
                        crop.to_image(resolution=150).save(str(out))
                    except Exception:
                        continue
                    doc.images.append(
                        ExtractedImage(
                            path=str(out),
                            page=page_no,
                            width=width,
                            height=height,
                            surrounding_text=_surrounding_text(page, image),
                        )
                    )
    return doc
