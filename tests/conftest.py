"""Shared fixtures: a small in-memory corpus and retriever (no DB required)."""

from __future__ import annotations

import pytest

from uae_copilot.embeddings import LocalTfidfEmbedder
from uae_copilot.models import Chunk
from uae_copilot.retrieval.retriever import HybridRetriever

_CORPUS = [
    (1, "FTA VAT Guide", "Article 13 — Mandatory Tax Registration",
     "A person must register for VAT where taxable supplies and imports exceeded "
     "the mandatory registration threshold of AED 375,000 over the previous 12 months."),
    (2, "FTA VAT Guide", "Article 17 — Voluntary Tax Registration",
     "A person may register for VAT voluntarily where taxable supplies or expenses "
     "exceeded the voluntary registration threshold of AED 187,500."),
    (3, "FTA Corporate Tax Guide", "Article 3 — Corporate Tax Rate",
     "Corporate Tax is 0% on taxable income up to AED 375,000 and 9% on the portion "
     "of taxable income exceeding AED 375,000."),
    (4, "FTA Corporate Tax Guide", "Article 21 — Small Business Relief",
     "A resident person may elect for Small Business Relief where revenue does not "
     "exceed AED 3,000,000, available for tax periods ending on or before 31 December 2026."),
    (5, "MOHRE Labour Law Guide", "Article 29 — Annual Leave",
     "A worker who has completed one year of continuous service is entitled to annual "
     "leave of 30 days with full pay for each year of service."),
    (6, "MOHRE Labour Law Guide", "Article 51 — End of Service Gratuity",
     "A full-time foreign worker receives 21 days basic wage for each of the first five "
     "years of service and 30 days for each year thereafter, capped at two years wage."),
    (7, "MOHRE Labour Law Guide", "Article 30 — Maternity Leave",
     "A female worker is entitled to maternity leave of 60 days: the first 45 days with "
     "full pay and the following 15 days with half pay."),
    (8, "MOHRE Labour Law Guide", "Article 19 — Overtime",
     "Overtime is paid at the basic wage plus 25 percent, and plus 50 percent when "
     "worked between 10 pm and 4 am."),
]


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    return [
        Chunk(
            id=cid, source_document=doc, section_or_article=sec,
            page_number=1, chunk_index=cid - 1,
            content=f"{sec}. {body}",
        )
        for cid, doc, sec, body in _CORPUS
    ]


@pytest.fixture(scope="session")
def retriever(chunks: list[Chunk]) -> HybridRetriever:
    embedder = LocalTfidfEmbedder(dim=64)
    embedder.fit([c.content for c in chunks])
    return HybridRetriever.from_chunks(chunks, embedder)
