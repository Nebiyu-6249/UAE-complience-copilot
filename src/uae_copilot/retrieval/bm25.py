"""BM25 lexical index over the chunk corpus.

Complements dense retrieval: BM25 nails exact-term matches (article numbers,
"AED 375,000", "gratuity") that a compressed dense embedding can blur.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..models import Chunk

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokenizer shared by indexing and querying."""
    return _WORD_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 index mapping queries to `(chunk_id, score)` rankings."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._ids = [c.id for c in chunks]
        # Index the section label alongside the body so "Article 29" matches.
        corpus = [
            tokenize(f"{c.section_or_article} {c.content}") for c in chunks
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Return the top `limit` chunks as `(chunk_id, bm25_score)` pairs."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self._ids, scores), key=lambda t: t[1], reverse=True
        )
        return [(cid, float(s)) for cid, s in ranked[:limit] if s > 0.0]
