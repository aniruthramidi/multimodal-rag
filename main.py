#!/usr/bin/env python3
"""CLI entry point for Multimodal RAG.

Examples:
    python main.py --file data/sample_docs/annual_report.pdf \
        --query "What was Q4 revenue?"
    python main.py --file report.pdf --query "Summarise the key findings" \
        --skip-images
    python main.py --file report.pdf --interactive
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Load .env if present (simple KEY=VALUE, no extra dependency).
_env = Path(__file__).parent / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

from src.pipeline import MultimodalRAG  # noqa: E402


def _top_k(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--top-k must be an integer") from None
    if not 1 <= parsed <= 20:
        raise argparse.ArgumentTypeError("--top-k must be between 1 and 20")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal RAG over a PDF")
    parser.add_argument("--file", required=True, help="Path to PDF document")
    parser.add_argument("--query", help="Question to answer")
    parser.add_argument("--model", default="gpt-4",
                        help="Text generation model (default: gpt-4)")
    parser.add_argument("--vision-model", default="gpt-4o-mini",
                        help="Vision model for image captioning (default: gpt-4o-mini)")
    parser.add_argument("--skip-images", action="store_true",
                        help="Skip image captioning")
    parser.add_argument("--skip-tables", action="store_true",
                        help="Skip table description generation")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive Q&A loop after indexing")
    parser.add_argument("--top-k", type=_top_k, default=3,
                        help="Hits per modality index, 1-20 (default: 3)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.query is not None and not args.query.strip():
        parser.error("--query must not be blank")
    for name in ("model", "vision_model"):
        value = getattr(args, name).strip()
        if not value or any(ch.isspace() for ch in value):
            parser.error(f"--{name.replace('_', '-')} must be a single model name")
        setattr(args, name, value)

    if not Path(args.file).exists():
        print(f"Error: file not found: {args.file}", file=sys.stderr)
        return 1
    if not args.query and not args.interactive:
        parser.error("provide --query or --interactive")

    rag = MultimodalRAG(
        model=args.model,
        vision_model=args.vision_model,
        skip_images=args.skip_images,
        skip_tables=args.skip_tables,
    )
    try:
        doc = rag.index_pdf(args.file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    stats = rag.stats()
    print(
        f"Indexed {args.file}: {len(doc.text_blocks)} text blocks, "
        f"{len(doc.images)} images, {len(doc.tables)} tables "
        f"(embedder: {stats['text']['embedder']}, "
        f"index backend: {stats['text']['backend']}, "
        f"LLM: {'OpenAI ' + args.model if os.environ.get('OPENAI_API_KEY') else 'extractive fallback'})"
    )

    def ask(question: str) -> None:
        answer = rag.ask(question, top_k=args.top_k)
        print(f"\nQ: {question}")
        print(f"[route: {answer.route.value} | sources: "
              + ", ".join(
                  f"{h.item.modality} p.{h.item.page} ({h.score:.2f})"
                  for h in answer.hits
              )
              + "]")
        print(answer.text)

    if args.query:
        ask(args.query)
    if args.interactive:
        print("\nInteractive mode — type a question, 'quit' to exit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"quit", "exit", ""}:
                break
            ask(question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
