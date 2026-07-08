"""Pydantic data models shared across the pipeline.

`Answer` is the structured output the generation node is forced to produce, and
its `citations` are what the faithfulness guardrail verifies against the chunks
that were actually retrieved.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["high", "medium", "low"]

LEGAL_DISCLAIMER = (
    "This is an automated information tool for UAE SME compliance and is not "
    "legal or tax advice. Verify against the cited official source and consult "
    "a qualified professional before acting."
)


class Chunk(BaseModel):
    """A single retrievable passage with its provenance metadata."""

    id: int
    source_document: str
    section_or_article: str
    page_number: int
    chunk_index: int
    content: str

    def citation_key(self) -> tuple[str, str]:
        """Normalised (document, section) key used by the faithfulness check."""
        return (_norm(self.source_document), _norm(self.section_or_article))


class ScoredChunk(BaseModel):
    """A chunk carrying its retrieval scores through the pipeline."""

    chunk: Chunk
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    """A citation to an exact document, section/article, and page."""

    document: str
    section: str
    page: int


class Answer(BaseModel):
    """Structured answer returned by the generation node (Pydantic-enforced)."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Confidence = "low"


class SubQuestion(BaseModel):
    """One decomposed sub-question plus what was retrieved for it."""

    question: str
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    grounded: bool = False
    top_score: float = 0.0


class GuardrailReport(BaseModel):
    """Outcome of the post-generation faithfulness check."""

    passed: bool
    verified_citations: list[Citation] = Field(default_factory=list)
    hallucinated_citations: list[Citation] = Field(default_factory=list)
    unsupported_claim_ratio: float = 0.0
    notes: str = ""


class AnswerResponse(BaseModel):
    """Full response envelope returned by the API and stored in the query log."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Confidence = "low"
    grounded: bool
    covered_by_corpus: bool
    disclaimer: str = LEGAL_DISCLAIMER
    guardrail: GuardrailReport | None = None
    sub_questions: list[str] = Field(default_factory=list)
    retrieved_chunks: list[ScoredChunk] = Field(default_factory=list)

    # Observability
    request_id: str = ""
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""


def _norm(text: str) -> str:
    """Normalise a document/section string for robust equality matching."""
    return " ".join(text.lower().replace("article", "").split())
