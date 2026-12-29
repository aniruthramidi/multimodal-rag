"""Multimodal RAG: text, image and table retrieval over PDFs."""

__all__ = ["MultimodalRAG"]


def __getattr__(name: str):
    if name == "MultimodalRAG":
        from .pipeline import MultimodalRAG

        return MultimodalRAG
    raise AttributeError(name)
