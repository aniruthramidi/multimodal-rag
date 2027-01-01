# 04 — Multimodal RAG

A Retrieval-Augmented Generation system that understands **text, images, and
tables** inside PDF documents.

A text-only RAG can't answer *"What does the architecture diagram show?"* —
this system can. It extracts every content type from the document, builds a
dedicated search index per modality, routes each query to the right index,
and generates an answer that explicitly cites whether the information came
from a paragraph, a chart, or a data table (`[Text p.1]`, `[Image p.1]`,
`[Table p.1]`).

## What "Multimodal" Means

| Query | Text-only RAG | This System |
|---|---|---|
| "Explain the authentication flow" | ✅ Can answer | ✅ Can answer |
| "What does the flowchart in section 3 show?" | ❌ Cannot answer | ✅ Captions image, answers from description |
| "What was Q4 revenue?" | ⚠️ Only if table was also in prose | ✅ Extracts table, generates description |
| "Summarise all key findings" | ✅ Partial | ✅ Draws from text + images + tables |

## Architecture

```
PDF Document
     │
     ▼
┌────────────────────┐
│  multimodal_parser │  ── pdfplumber extracts text / tables / images
└────────┬───────────┘
         │
    ┌────┴─────────────────────────────────┐
    ▼                ▼                     ▼
┌─────────┐   ┌────────────┐    ┌─────────────────┐
│  Text   │   │   Images   │    │     Tables      │
│ Blocks  │   │  (PNG files)│    │ (list of lists) │
└────┬────┘   └─────┬──────┘    └────────┬────────┘
     │              │                    │
     │         GPT-4V caption       LLM description
     │              │                    │
     ▼              ▼                    ▼
┌──────────┐ ┌────────────┐   ┌──────────────────┐
│  FAISS   │ │   FAISS    │   │     FAISS        │
│ Text Idx │ │ Image Idx  │   │   Table Idx      │
└────┬─────┘ └─────┬──────┘   └────────┬─────────┘
     └─────────────┴─────────────────── ┘
                         │
                  ┌──────┴──────┐
                  │ Query Router│  ── classifies query → TEXT / IMAGE / TABLE / ALL
                  └──────┬──────┘
                         │
                  ┌──────┴──────┐
                  │Multi-Retriev│  ── fetches top-k from relevant indexes, merges
                  └──────┬──────┘
                         │
                  ┌──────┴──────┐
                  │  Generator  │  ── GPT-4 builds final answer from mixed context
                  └─────────────┘
```

## Model Comparison

| Modality | Model | Why |
|---|---|---|
| Text | all-MiniLM-L6-v2 | Fast, free, runs locally, strong retrieval quality |
| Images | GPT-4V (gpt-4o-mini) | Understands visual content — charts, diagrams, photos |
| Tables | GPT-3.5 / GPT-4 | Strong at structured data reasoning; converts rows to prose |
| Generation | GPT-4 | Best reasoning across mixed text / image / table context |

Alternative (cost-free images): LLaVA via Ollama runs locally and produces
comparable captions without API charges.

### Offline fallbacks (no API key needed)

The project runs end-to-end with **no key and no model download**:

| Component | With `OPENAI_API_KEY` | Without a key |
|---|---|---|
| Embeddings | MiniLM if `sentence-transformers` installed | Pure-numpy TF-IDF embedder |
| Vector index | FAISS `IndexFlatIP` | FAISS if installed, else numpy cosine |
| Image captioning | GPT-4V (`--vision-model`) | Caption built from page/size + text surrounding the image in the PDF |
| Table description | LLM prose + verbatim rows | Deterministic prose from header + rows (values verbatim) |
| Answer generation | GPT-4 (`--model`) with modality citations | Extractive answer quoting retrieved evidence with the same citations |

The fallbacks never invent content: offline answers quote the document, and
offline image captions say they come from surrounding text, not the pixels.

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ (hard requirement) | Code uses `X \| None` union-type syntax that only parses on 3.10+ |
| OpenAI API key | **Optional** — enables GPT-4 generation, GPT-4V captioning and LLM table descriptions; without it the offline fallbacks above are used |
| A PDF with mixed content | `data/sample_docs/annual_report.pdf` ships with prose + a revenue table + an architecture-diagram image (regenerate with `python scripts/make_sample_pdf.py`) |

## Setup

```bash
cd 04-multimodal-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optional: set OPENAI_API_KEY
```

For real MiniLM embeddings instead of TF-IDF:
`pip install sentence-transformers` (uncomment it in `requirements.txt`).

## Usage

```bash
# Ask a single question
python main.py --file data/sample_docs/annual_report.pdf \
               --query "What was Q4 revenue?"

# Skip image captioning during development (saves GPT-4V cost)
python main.py --file data/sample_docs/annual_report.pdf \
               --query "Summarise the key findings" --skip-images

# Skip both images and tables (fastest, text-only mode)
python main.py --file data/sample_docs/annual_report.pdf \
               --query "What is the authentication flow?" \
               --skip-images --skip-tables

# Interactive Q&A loop
python main.py --file data/sample_docs/annual_report.pdf --interactive

# Use a different model
python main.py --file data/sample_docs/annual_report.pdf \
               --query "Describe the architecture diagram" \
               --model gpt-4o --vision-model gpt-4o
```

### Full CLI reference

```
--file           Path to PDF document (required)
--query          Question to answer
--model          Text generation model (default: gpt-4)
--vision-model   Vision model for image captioning (default: gpt-4o-mini)
--skip-images    Skip GPT-4V image captioning
--skip-tables    Skip LLM table description generation
--interactive    Interactive Q&A loop after indexing
--top-k          Hits per modality index (default: 3)
```

### Sample run (offline fallback mode, verified)

```
$ python main.py --file data/sample_docs/annual_report.pdf --query "What was Q4 revenue?"
Indexed ...: 3 text blocks, 1 images, 1 tables (embedder: tfidf-fallback, index backend: faiss, LLM: extractive fallback)
[route: TABLE | sources: table p.1 (0.30)]
- Table on page 1 with columns: Quarter, Revenue (USD millions), ...
  Quarter: Q4; Revenue (USD millions): 4.8; Active Users: 150000; Growth %: 31. [Table p.1]
```

"Explain the authentication flow" routes to TEXT, "What does the
architecture diagram show?" routes to IMAGE, and "Summarise all key
findings" routes to ALL and cites text, image and table sources.

## Tests

```bash
pip install pytest ruff
python -m pytest -q   # 82 offline tests: router (incl. plurals), chunking,
                      # TF-IDF numeric tokens, parser errors, table prose
                      # and CSV export, index search/persistence, caption
                      # cache, config (.env BOM/export), CLI + retriever
                      # validation, generator dedupe
                      # and citations, end-to-end Q&A on the sample PDF
ruff check .          # same lint step CI runs on Python 3.10 and 3.12
```

## Cost Considerations

⚠️ GPT-4V calls cost more. Use `--skip-images` during development.
Approximate costs per document (GPT-4V "high" detail, ~1024×1024 images):

- Each image ≈ 765 input tokens ≈ $0.008–0.01 at current pricing
- A 50-page document with 20 images ≈ $0.15–0.20 in image captioning alone
- Captions are cached in `data/extracted/caption_cache.json` keyed by image
  hash, model and context, so re-indexing the same PDF does not re-caption

Cost optimisation tips:

- `--skip-images` — bypass GPT-4V entirely during development
- Use LLaVA locally (free) for development, GPT-4V for production
- Use gpt-3.5-turbo / gpt-4o-mini for table descriptions (cheaper, still
  good at structured data)

## What This Can vs Cannot Answer

**CAN answer (multimodal RAG)**

- "What does the flowchart in section 3 show?" → image caption search
- "What was Q3 revenue according to the table?" → table description search
- "Describe the network architecture diagram" → image caption search
- "What were the year-over-year growth percentages?" → table search
- "Explain the data pipeline shown in figure 2" → image + text combined

**CANNOT answer (text-only RAG)**

- "What does the flowchart in section 3 show?" — no image content indexed
- "What was Q3 revenue?" — only if the number also appeared in prose

## Comparison with Project 1 (Basic RAG)

| Feature | Project 1 (Basic RAG) | Project 4 (Multimodal RAG) |
|---|---|---|
| Content types | Text only | Text + Images + Tables |
| Indexes | 1 FAISS index | 3 FAISS indexes |
| Embedding model | all-MiniLM-L6-v2 | all-MiniLM-L6-v2 (same, TF-IDF fallback) |
| LLM calls | Generation only | Captioning + Table desc + Generation |
| Query routing | None (always searches) | Router classifies query → selects relevant index(es) |
| Image understanding | ❌ | ✅ GPT-4V captions |
| Table understanding | ❌ | ✅ LLM-generated descriptions |
| Cost | Low (local embeddings) | Medium–High (GPT-4V for images) |
| Complexity | Low | High |

New concepts introduced in this project:

- Multimodal document parsing (pdfplumber)
- Vision model integration (GPT-4V via base64 image encoding)
- Multiple specialised FAISS indexes (one per modality)
- Query routing / intent classification
- Cross-modality result merging and ranking
- Modality-aware generation prompts

## Project Structure

```
04-multimodal-rag/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── sample_docs/
│   │   └── annual_report.pdf   ← sample: prose + table + diagram
│   └── extracted/
│       ├── images/             ← PNG files extracted from PDFs
│       └── tables/             ← CSV files extracted from PDFs
├── scripts/
│   └── make_sample_pdf.py      ← regenerates the sample PDF
├── src/
│   ├── multimodal_parser.py    ← PDF → text + images + tables
│   ├── embeddings.py           ← MiniLM if available, else TF-IDF
│   ├── vector_index.py         ← FAISS, else numpy cosine
│   ├── text_indexer.py         ← FAISS index for text chunks
│   ├── image_processor.py      ← GPT-4V image captioning (+ fallback)
│   ├── image_indexer.py        ← FAISS index for image captions
│   ├── table_processor.py      ← LLM table → prose (+ deterministic)
│   ├── table_indexer.py        ← FAISS index for table descriptions
│   ├── query_router.py         ← Classify query → modality(ies)
│   ├── multi_retriever.py      ← Fetch + merge results from indexes
│   ├── generator.py            ← Build prompt + call LLM (+ extractive)
│   └── pipeline.py             ← parse → index → route → retrieve → answer
├── tests/                     ← 82 offline tests (see Tests above)
└── main.py                     ← CLI entry point
```


## Demo (offline, sample PDF)

```bash
$ python main.py --file data/sample_docs/annual_report.pdf --query "What was Q4 revenue?"
Indexed data/sample_docs/annual_report.pdf: 3 text blocks, 1 images, 1 tables
Q: What was Q4 revenue?
[route: TABLE | sources: table p.1 (0.30)]
... Quarter: Q4; Revenue (USD millions): 4.8; Active Users: 150000;
Growth %: 31. [Table p.1]

$ python main.py --file data/sample_docs/annual_report.pdf \
    --query "What does the architecture diagram show?"
[route: IMAGE | sources: image p.1 (0.34)]
... client talks to the API gateway, which routes to the tracking
service backed by PostgreSQL and a Redis cache. [Image p.1]
```

Indexes can be persisted with `VectorIndex.save(dir)` / `VectorIndex.load(dir)`
so a document is parsed and embedded once. See
[CONTRIBUTING.md](CONTRIBUTING.md) for development setup; CI runs the offline
test suite on Python 3.10 and 3.12.
