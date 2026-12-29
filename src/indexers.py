"""Per-modality index builders (text / image / table).

Kept in one module; ``text_indexer``, ``image_indexer`` and
``table_indexer`` re-export these so the documented project structure works.
"""
from __future__ import annotations

from .image_processor import caption_image
from .multimodal_parser import ParsedDocument
from .table_processor import describe_table
from .vector_index import IndexedItem, VectorIndex


def build_text_index(doc: ParsedDocument) -> VectorIndex:
    items = [
        IndexedItem(text=b.text, modality="text", page=b.page)
        for b in doc.text_blocks
    ]
    return VectorIndex("text").build(items)


def build_image_index(
    doc: ParsedDocument, vision_model: str = "gpt-4o-mini"
) -> VectorIndex:
    items = []
    for image in doc.images:
        caption = caption_image(image, vision_model=vision_model)
        items.append(
            IndexedItem(
                text=caption,
                modality="image",
                page=image.page,
                metadata={"path": image.path},
            )
        )
    return VectorIndex("image").build(items)


def build_table_index(doc: ParsedDocument, model: str = "gpt-4o-mini") -> VectorIndex:
    items = []
    for table in doc.tables:
        items.append(
            IndexedItem(
                text=describe_table(table, model=model),
                modality="table",
                page=table.page,
                metadata={"csv_path": table.csv_path, "rows": table.rows},
            )
        )
    return VectorIndex("table").build(items)
