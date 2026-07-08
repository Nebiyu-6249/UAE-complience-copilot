"""Hybrid retrieval: vector + BM25 → reciprocal rank fusion → rerank."""

from .retriever import HybridRetriever

__all__ = ["HybridRetriever"]
