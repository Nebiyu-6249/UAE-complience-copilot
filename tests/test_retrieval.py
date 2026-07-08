"""Retrieval returns the expected chunk for a handful of known questions."""

from __future__ import annotations

import pytest

from uae_copilot.retrieval.grounding import grounding_score
from uae_copilot.retrieval.retriever import HybridRetriever, reciprocal_rank_fusion


@pytest.mark.parametrize(
    "question,expected_section_contains",
    [
        ("What is the mandatory VAT registration threshold?", "Article 13"),
        ("Can I register for VAT voluntarily?", "Article 17"),
        ("What are the corporate tax rates?", "Article 3"),
        ("small business relief revenue limit", "Article 21"),
        ("annual leave after one year", "Article 29"),
        ("end of service gratuity calculation", "Article 51"),
        ("maternity leave duration", "Article 30"),
        ("overtime pay rate", "Article 19"),
    ],
)
def test_top_chunk_is_expected(retriever: HybridRetriever, question: str, expected_section_contains: str) -> None:
    results = retriever.retrieve(question, top_k=3)
    assert results, "retrieval returned no chunks"
    assert expected_section_contains in results[0].chunk.section_or_article


def test_scores_are_populated(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("VAT registration threshold", top_k=3)
    top = results[0]
    assert top.rerank_score > 0
    assert top.rrf_score > 0
    # metadata carried through for citation
    assert top.chunk.source_document
    assert top.chunk.section_or_article
    assert top.chunk.page_number >= 1


def test_in_corpus_scores_higher_than_out_of_corpus(retriever: HybridRetriever) -> None:
    in_res = retriever.retrieve("annual leave entitlement after one year", top_k=3)
    out_res = retriever.retrieve("how do I register a trademark in the UAE", top_k=3)
    assert grounding_score("annual leave entitlement after one year", in_res) > grounding_score(
        "how do I register a trademark in the UAE", out_res
    )


def test_reciprocal_rank_fusion_math() -> None:
    fused = reciprocal_rank_fusion([[(1, 0.9), (2, 0.5)], [(2, 3.0), (3, 1.0)]], k=60)
    # id 2 appears in both lists so it should score highest
    assert max(fused, key=lambda cid: fused[cid]) == 2
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
