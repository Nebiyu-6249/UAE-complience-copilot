"""Pluggable embedding providers.

The default `LocalTfidfEmbedder` is a classical TF-IDF + Truncated-SVD (LSA)
dense embedder. It needs no model download, which matters because the build
sandbox blocks huggingface.co. It is fit on the corpus at ingest time and
persisted with joblib so query-time embeddings use the exact same projection.

The `Embedder` protocol is deliberately small so a production embedder
(Voyage, OpenAI, or a local sentence-transformers cross-encoder when the
network allows) drops in without touching the retriever.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from .config import Settings, get_settings


@runtime_checkable
class Embedder(Protocol):
    """Minimal embedding interface used by ingest + retrieval."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalTfidfEmbedder:
    """Offline dense embedder: TF-IDF (word + char n-grams) → SVD → L2 normalise.

    Cosine similarity on the normalised vectors is the inner product, which is
    exactly what pgvector's cosine operator scores against.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dimension = dim
        self._pipeline: Pipeline | None = None

    def fit(self, texts: list[str]) -> None:
        """Fit the TF-IDF vocabulary and SVD projection on the corpus."""
        n_docs = len(texts)
        # SVD components must be < n_features and < n_samples.
        n_components = min(self.dimension, max(2, n_docs - 1))
        self._pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                        stop_words="english",
                    ),
                ),
                ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
                ("norm", Normalizer(copy=False)),
            ]
        )
        self._pipeline.fit(texts)
        self.dimension = n_components

    def _require_fit(self) -> Pipeline:
        if self._pipeline is None:
            raise RuntimeError("LocalTfidfEmbedder used before fit()/load().")
        return self._pipeline

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._require_fit().transform(texts)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"pipeline": self._pipeline, "dimension": self.dimension}, path)

    @classmethod
    def load(cls, path: str) -> "LocalTfidfEmbedder":
        payload = joblib.load(path)
        obj = cls(dim=payload["dimension"])
        obj._pipeline = payload["pipeline"]
        obj.dimension = payload["dimension"]
        return obj


def get_embedder(settings: Settings | None = None, *, load: bool = True) -> Embedder:
    """Factory returning the configured embedder.

    With `load=True` (default) it loads the persisted local embedder from disk
    for query time. Ingest calls this with `load=False` and then fits.
    """
    settings = settings or get_settings()
    if settings.embedding_provider == "local":
        if load and os.path.exists(settings.embedding_model_path):
            return LocalTfidfEmbedder.load(settings.embedding_model_path)
        return LocalTfidfEmbedder(dim=settings.embedding_dim)
    if settings.embedding_provider in ("voyage", "openai"):  # pragma: no cover
        raise NotImplementedError(
            f"Embedding provider '{settings.embedding_provider}' requires network "
            "access and an API key. The sandbox this was built in blocks those, "
            "so 'local' is the default. Wire the adapter here for production."
        )
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
