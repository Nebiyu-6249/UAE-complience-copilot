"""Grounding score used to decide whether to answer or refuse.

Empirically, on this corpus, *token recall* (how many of the question's content
words appear in the top retrieved chunk) separates in-corpus from out-of-corpus
questions far more cleanly than the fused rerank score does — because the local
TF-IDF/LSA vector similarity saturates high on a small corpus. So grounding is
recall-dominant, blended with a little of the rerank signal.

This is the offline embedder's honest limitation: a paraphrase using vocabulary
absent from the corpus scores low on recall. A production dense embedder would
add synonym robustness; the interface is unchanged when you swap it in.
"""

from __future__ import annotations

import re

from ..models import ScoredChunk

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "in", "for", "on", "and", "or", "is", "are",
    "do", "does", "if", "you", "your", "with", "as", "at", "by", "under", "per",
    "than", "not", "need", "can", "what", "how", "many", "when", "which", "was",
    "will", "would", "i", "my", "me", "be", "that", "this", "it", "am", "get",
}


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1}


def token_recall(query: str, text: str) -> float:
    """Fraction of the query's content words present in `text`."""
    q = _tokens(query)
    if not q:
        return 0.0
    return len(q & _tokens(text)) / len(q)


def grounding_score(query: str, scored: list[ScoredChunk], w_recall: float = 0.7) -> float:
    """Blend of top-chunk token recall and its rerank score."""
    if not scored:
        return 0.0
    top = scored[0]
    return w_recall * token_recall(query, top.chunk.content) + (1 - w_recall) * top.rerank_score
