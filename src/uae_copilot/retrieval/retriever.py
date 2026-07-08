"""Hybrid retriever: dense (pgvector) + BM25, fused with reciprocal rank fusion,
then reranked. Every returned chunk carries its source document, section/article
and page number straight through to the cited answer.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..config import Settings, get_settings
from ..embeddings import Embedder, get_embedder
from ..models import Chunk, ScoredChunk
from .bm25 import BM25Index
from .rerank import FeatureReranker, Reranker, get_reranker

# A vector-search backend: (query_embedding, limit) -> [(chunk_id, similarity)]
VectorSearchFn = Callable[[np.ndarray, int], list[tuple[int, float]]]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], k: int
) -> dict[int, float]:
    """Fuse multiple ranked id-lists into one RRF score per id.

    RRF score = Σ 1 / (k + rank), rank being 1-based within each input list.
    It needs no score calibration across retrievers, which is why it is the
    standard choice for combining BM25 with dense similarity.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (cid, _score) in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    """Combines dense + lexical retrieval, RRF fusion, and reranking."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        vector_search: VectorSearchFn,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.vector_search = vector_search
        self.reranker = reranker or FeatureReranker()
        self._chunks_by_id = {c.id: c for c in chunks}
        self._bm25 = BM25Index(chunks)

    # --- constructors -------------------------------------------------------

    @classmethod
    def from_postgres(cls, settings: Settings | None = None) -> "HybridRetriever":
        """Build a retriever backed by the pgvector chunk store."""
        from .. import db

        settings = settings or get_settings()
        chunks = db.fetch_all_chunks()
        embedder = get_embedder(settings, load=True)
        return cls(
            chunks=chunks,
            embedder=embedder,
            vector_search=db.vector_search,
            reranker=get_reranker(settings),
            settings=settings,
        )

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Chunk],
        embedder: Embedder,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
    ) -> "HybridRetriever":
        """Build an in-memory retriever (no Postgres) — used in unit tests.

        Embeds the chunk corpus once and does cosine search with numpy so the
        retrieval logic can be exercised without a database.
        """
        matrix = embedder.embed_documents([c.content for c in chunks])
        ids = [c.id for c in chunks]

        def _search(vec: np.ndarray, limit: int) -> list[tuple[int, float]]:
            sims = matrix @ np.asarray(vec, dtype=np.float32)
            order = np.argsort(-sims)[:limit]
            return [(ids[i], float(sims[i])) for i in order]

        return cls(chunks, embedder, _search, reranker, settings)

    # --- retrieval ----------------------------------------------------------

    def retrieve(
        self, query: str, top_k: int | None = None, candidates: int | None = None
    ) -> list[ScoredChunk]:
        """Retrieve the top_k most relevant chunks for a query."""
        top_k = top_k or self.settings.retrieval_top_k
        candidates = candidates or self.settings.retrieval_candidates

        query_vec = self.embedder.embed_query(query)
        vec_ranking = self.vector_search(query_vec, candidates)
        bm25_ranking = self._bm25.search(query, candidates)

        vec_scores = dict(vec_ranking)
        bm25_scores = dict(bm25_ranking)
        fused = reciprocal_rank_fusion([vec_ranking, bm25_ranking], self.settings.rrf_k)

        ordered_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:candidates]
        scored = [
            ScoredChunk(
                chunk=self._chunks_by_id[cid],
                vector_score=vec_scores.get(cid, 0.0),
                bm25_score=bm25_scores.get(cid, 0.0),
                rrf_score=fused[cid],
            )
            for cid in ordered_ids
            if cid in self._chunks_by_id
        ]
        reranked = self.reranker.rerank(query, scored)
        return reranked[:top_k]
