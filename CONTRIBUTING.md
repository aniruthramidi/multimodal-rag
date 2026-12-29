# Contributing

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff
```

No OpenAI key is needed for development: the offline fallbacks (TF-IDF
embeddings, surrounding-text captions, deterministic table prose, extractive
cited answers) exercise the full pipeline.

## Checks

```bash
python -m pytest -q
ruff check .
python main.py --file data/sample_docs/annual_report.pdf --query "What was Q4 revenue?"
```

## Guidelines

- Keep every answer cited by modality and page (`[Text p.N]`,
  `[Image p.N]`, `[Table p.N]`).
- Fallbacks must never invent content: quote the document or say the
  information is not present.
- Add a test for new routing, parsing or indexing behaviour.
- Regenerate the sample PDF with `python scripts/make_sample_pdf.py`
  (needs reportlab and matplotlib) if its content changes.
