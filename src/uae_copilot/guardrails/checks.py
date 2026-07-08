"""Faithfulness guardrail.

The core check is deterministic and does not trust the model: every citation in
the generated answer must correspond to a chunk that was actually retrieved for
this query. A citation to a document/article that was never retrieved is a
hallucinated citation and fails the guardrail. We also compute a lightweight
lexical-support ratio as a secondary signal.

On failure the caller either regenerates once with a stricter prompt or
downgrades the answer to low confidence — enforced in code, not just prompted.
"""

from __future__ import annotations

import re

from ..models import Answer, Citation, Chunk, GuardrailReport, ScoredChunk

_WORD_RE = re.compile(r"[a-z0-9]+")
_GENERIC_DOC = {"the", "of", "and", "guide", "law", "user", "federal", "uae",
                "decree", "no", "authority", "resources", "public"}


def _doc_tokens(name: str) -> set[str]:
    return {w for w in _WORD_RE.findall(name.lower()) if w not in _GENERIC_DOC}


def _section_number(section: str) -> str | None:
    m = re.search(r"\d+", section)
    return m.group(0) if m else None


def _docs_match(a: str, b: str) -> bool:
    ta, tb = _doc_tokens(a), _doc_tokens(b)
    if not ta or not tb:
        return a.lower().strip() == b.lower().strip()
    inter = ta & tb
    # Distinctive shared token (vat / corporate / labour) is enough.
    return bool(inter) and len(inter) / min(len(ta), len(tb)) >= 0.5


def _section_match(cited: str, chunk_section: str) -> bool:
    cn, sn = _section_number(cited), _section_number(chunk_section)
    if cn is not None and sn is not None:
        return cn == sn
    return cited.lower().strip() in chunk_section.lower() or chunk_section.lower() in cited.lower()


def _citation_supported(cit: Citation, chunks: list[Chunk]) -> bool:
    return any(
        _docs_match(cit.document, c.source_document) and _section_match(cit.section, c.section_or_article)
        for c in chunks
    )


def _tok(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 1}


def _lexical_support_ratio(answer_text: str, chunks: list[Chunk]) -> float:
    """Fraction of answer sentences lexically grounded in the retrieved text."""
    context = _tok(" ".join(c.content for c in chunks))
    sentences = [s for s in re.split(r"(?<=[.;:])\s+|\n", answer_text) if len(s.strip()) > 15]
    if not sentences:
        return 1.0
    grounded = 0
    for s in sentences:
        st = _tok(s)
        if st and len(st & context) / len(st) >= 0.4:
            grounded += 1
    return grounded / len(sentences)


def check_faithfulness(
    answer: Answer,
    retrieved: list[ScoredChunk],
    min_support: float = 0.5,
) -> GuardrailReport:
    """Verify the answer's citations against the chunks retrieved for the query."""
    chunks = [sc.chunk for sc in retrieved]
    verified: list[Citation] = []
    hallucinated: list[Citation] = []

    for cit in answer.citations:
        if _citation_supported(cit, chunks):
            verified.append(cit)
        else:
            hallucinated.append(cit)

    support = _lexical_support_ratio(answer.answer, chunks)
    has_answer = bool(answer.answer.strip())

    passed = (
        not hallucinated
        and (not has_answer or bool(verified))
        and support >= min_support
    )

    notes_parts: list[str] = []
    if hallucinated:
        notes_parts.append(f"{len(hallucinated)} citation(s) not traceable to retrieved chunks")
    if has_answer and not verified:
        notes_parts.append("answer has no verifiable citation")
    if support < min_support:
        notes_parts.append(f"lexical support {support:.2f} < {min_support}")

    return GuardrailReport(
        passed=passed,
        verified_citations=verified,
        hallucinated_citations=hallucinated,
        unsupported_claim_ratio=round(1.0 - support, 3),
        notes="; ".join(notes_parts) or "all citations traceable",
    )
