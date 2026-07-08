"""Rerankers applied to the fused candidate set (top 20 → top 5).

Default is a dependency-free feature reranker (the cross-encoder models a
`bge-reranker` would need are blocked in the build sandbox). It combines
query↔passage lexical overlap with the dense and lexical retrieval signals — a
strong, transparent stand-in that visibly improves ordering over raw fusion.
Set `RERANKER=llm` to score candidates with Claude instead when a key exists.
"""

from __future__ import annotations

import re
from typing import Protocol

from ..config import Settings, get_settings
from ..models import ScoredChunk

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "in", "for", "on", "and", "or", "is",
         "are", "do", "does", "if", "you", "your", "with", "as", "at", "by"}


def _tok(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1}


def _overlap(query: str, passage: str) -> float:
    q, p = _tok(query), _tok(passage)
    if not q or not p:
        return 0.0
    return len(q & p) / len(q)


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]: ...


class FeatureReranker:
    """Weighted blend of lexical overlap + dense + lexical retrieval scores."""

    def __init__(self, w_overlap: float = 0.55, w_vector: float = 0.25, w_bm25: float = 0.20) -> None:
        self.w_overlap = w_overlap
        self.w_vector = w_vector
        self.w_bm25 = w_bm25

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        max_bm25 = max((c.bm25_score for c in candidates), default=0.0) or 1.0
        for c in candidates:
            overlap = _overlap(query, f"{c.chunk.section_or_article} {c.chunk.content}")
            norm_vec = max(0.0, min(1.0, c.vector_score))
            norm_bm25 = c.bm25_score / max_bm25
            c.rerank_score = (
                self.w_overlap * overlap
                + self.w_vector * norm_vec
                + self.w_bm25 * norm_bm25
            )
        return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)


class LLMReranker:
    """Relevance scoring by Claude (0-10 per candidate). Used only with a key."""

    def __init__(self, settings: Settings) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.llm_model
        self._fallback = FeatureReranker()

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        from pydantic import BaseModel

        class _Scores(BaseModel):
            scores: list[float]

        listing = "\n".join(
            f"[{i}] {c.chunk.section_or_article}: {c.chunk.content[:280]}"
            for i, c in enumerate(candidates)
        )
        try:
            resp = self._client.messages.parse(
                model=self._model,
                max_tokens=512,
                system=(
                    "Score each passage 0-10 for how well it helps answer the "
                    "question. Return scores in the same order as the passages."
                ),
                messages=[{"role": "user", "content": f"Question: {query}\n\n{listing}"}],
                output_format=_Scores,
            )
            scores = resp.parsed_output.scores
            for c, s in zip(candidates, scores):
                c.rerank_score = float(s) / 10.0
            return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
        except Exception:
            return self._fallback.rerank(query, candidates)


def get_reranker(settings: Settings | None = None) -> Reranker:
    settings = settings or get_settings()
    if settings.reranker == "llm" and settings.resolved_llm_provider == "anthropic":
        return LLMReranker(settings)
    return FeatureReranker()
