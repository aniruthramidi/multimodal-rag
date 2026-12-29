"""End-to-end pipeline: parse -> caption/describe -> index -> route ->
retrieve -> generate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .generator import generate_answer
from .indexers import build_image_index, build_table_index, build_text_index
from .multi_retriever import MultiRetriever
from .multimodal_parser import ParsedDocument, parse_pdf
from .query_router import Route
from .vector_index import SearchHit, VectorIndex


@dataclass
class Answer:
    query: str
    route: Route
    hits: list[SearchHit]
    text: str


class MultimodalRAG:
    def __init__(
        self,
        model: str = "gpt-4",
        vision_model: str = "gpt-4o-mini",
        skip_images: bool = False,
        skip_tables: bool = False,
    ) -> None:
        self.model = model
        self.vision_model = vision_model
        self.skip_images = skip_images
        self.skip_tables = skip_tables
        self.document: ParsedDocument | None = None
        self.retriever: MultiRetriever | None = None
        self.indexes: dict[str, VectorIndex] = {}

    def index_pdf(self, pdf_path: str | Path) -> ParsedDocument:
        self.document = parse_pdf(
            pdf_path,
            extract_images=not self.skip_images,
            extract_tables=not self.skip_tables,
        )
        text_index = build_text_index(self.document)
        image_index = (
            VectorIndex("image")
            if self.skip_images
            else build_image_index(self.document, vision_model=self.vision_model)
        )
        table_index = (
            VectorIndex("table")
            if self.skip_tables
            else build_table_index(self.document)
        )
        self.indexes = {
            "text": text_index,
            "image": image_index,
            "table": table_index,
        }
        self.retriever = MultiRetriever(text_index, image_index, table_index)
        return self.document

    def ask(self, query: str, top_k: int = 3) -> Answer:
        if self.retriever is None:
            raise RuntimeError("Call index_pdf() before ask().")
        route, hits = self.retriever.retrieve(query, top_k=top_k)
        text = generate_answer(query, hits, model=self.model)
        return Answer(query=query, route=route, hits=hits, text=text)

    def stats(self) -> dict[str, dict[str, object]]:
        return {
            modality: {
                "items": len(index),
                "backend": index.backend,
                "embedder": index.embedder.name,
            }
            for modality, index in self.indexes.items()
        }
