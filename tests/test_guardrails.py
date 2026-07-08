"""The faithfulness guardrail must catch a fabricated citation."""

from __future__ import annotations

from uae_copilot.guardrails.checks import check_faithfulness
from uae_copilot.models import Answer, Chunk, Citation, ScoredChunk


def _retrieved() -> list[ScoredChunk]:
    chunks = [
        Chunk(id=1, source_document="FTA VAT Guide", section_or_article="Article 13 — Mandatory Tax Registration",
              page_number=1, chunk_index=0,
              content="A person must register for VAT where taxable supplies exceeded AED 375,000."),
        Chunk(id=2, source_document="MOHRE Labour Law Guide", section_or_article="Article 29 — Annual Leave",
              page_number=1, chunk_index=1,
              content="A worker who has completed one year of service is entitled to 30 days of annual leave."),
    ]
    return [ScoredChunk(chunk=c, rerank_score=0.8) for c in chunks]


def test_valid_citation_passes() -> None:
    answer = Answer(
        answer="A person must register for VAT where taxable supplies exceeded AED 375,000.",
        citations=[Citation(document="FTA VAT Guide", section="Article 13", page=1)],
        confidence="high",
    )
    report = check_faithfulness(answer, _retrieved())
    assert report.passed is True
    assert report.hallucinated_citations == []
    assert len(report.verified_citations) == 1


def test_fabricated_citation_is_flagged() -> None:
    # Article 99 was never retrieved — this is a hallucinated citation.
    answer = Answer(
        answer="A worker is entitled to 30 days of annual leave after one year of service.",
        citations=[
            Citation(document="MOHRE Labour Law Guide", section="Article 29", page=1),
            Citation(document="FTA Corporate Tax Guide", section="Article 99", page=7),
        ],
        confidence="high",
    )
    report = check_faithfulness(answer, _retrieved())
    assert report.passed is False
    assert any(c.section == "Article 99" for c in report.hallucinated_citations)
    # the genuine citation is still recognised as verified
    assert any(c.section == "Article 29" for c in report.verified_citations)


def test_citation_to_wrong_document_is_flagged() -> None:
    # Article 13 exists, but in the VAT guide, not the labour guide.
    answer = Answer(
        answer="Registration is required above the threshold.",
        citations=[Citation(document="MOHRE Labour Law Guide", section="Article 13", page=1)],
        confidence="medium",
    )
    report = check_faithfulness(answer, _retrieved())
    assert report.passed is False
    assert report.hallucinated_citations
