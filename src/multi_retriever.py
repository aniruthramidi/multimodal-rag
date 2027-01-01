"""Fetch top-k from the routed modality indexes and merge the results."""
from __future__ import annotations

from .query_router import Route, route_query
from .vector_index import SearchHit, VectorIndex


class MultiRetriever:
    def __init__(
        self,
        text_index: VectorIndex,
        image_index: VectorIndex,
        table_index: VectorIndex,
    ) -> None:
        self.indexes = {
            "text": text_index,
            "image": image_index,
            "table": table_index,
        }

    def retrieve(
        self, query: str, top_k: int = 3, route: Route | None = None
    ) -> tuple[Route, list[SearchHit]]:
        if not query.strip():
            # A blank query embeds to a zero vector; without this guard the
            # merge below would still surface an arbitrary zero-score hit
            # as if it were evidence for the (empty) question.
            raise ValueError("query must not be blank")
        if top_k <= 0:
            # Validate here too: with all indexes empty, search() is never
            # called, so its own top_k check would not fire.
            raise ValueError("top_k must be positive")
        route = route or route_query(query)
        hits: list[SearchHit] = []
        for modality in route.modalities:
            index = self.indexes.get(modality)
            if index is not None and len(index):
                hits.extend(index.search(query, top_k=top_k))
        # Merge across modalities by score; drop near-zero noise but always
        # keep the single best hit so a routed query never returns empty.
        hits.sort(key=lambda h: h.score, reverse=True)
        kept = [h for h in hits if h.score > 0.02]
        if not kept and hits:
            kept = hits[:1]
        if route is Route.ALL:
            # A summary should draw from every modality: guarantee the best
            # hit of each non-empty index is present.
            seen = {h.item.modality for h in kept}
            for hit in hits:
                if hit.item.modality not in seen:
                    kept.append(hit)
                    seen.add(hit.item.modality)
            kept.sort(key=lambda h: h.score, reverse=True)
        return route, kept[: max(top_k, len(route.modalities) * 2)]
