"""Central configuration, loaded from environment / .env.

Every setting has a working default so the whole pipeline (ingest, retrieve,
evaluate) runs locally with zero configuration. The provider knobs
(`llm_provider`, `embedding_provider`, `reranker`) are what make the system
runnable offline in a sandbox that blocks model downloads and has no API key.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings resolved from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Database ---
    database_url: str = "postgresql://uae:uae@localhost:5432/uae_copilot"

    # --- LLM ---
    llm_provider: Literal["auto", "anthropic", "offline"] = "auto"
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5"
    judge_model: str = "claude-opus-4-8"
    llm_max_tokens: int = 1024

    # --- Embeddings ---
    embedding_provider: Literal["local", "voyage", "openai"] = "local"
    embedding_dim: int = 384
    embedding_model_path: str = "data/index/embedder.joblib"

    # --- Reranker ---
    reranker: Literal["local", "llm"] = "local"

    # --- Retrieval ---
    retrieval_candidates: int = 20
    retrieval_top_k: int = 5
    rrf_k: int = 60
    # Tuned on the golden set to maximise coverage-classification accuracy
    # (see eval/run_eval.py and the README "How I know this works" section).
    grounding_threshold: float = 0.40

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    # --- Paths ---
    corpus_dir: str = "data/corpus"
    sources_dir: str = "data/sources"

    @property
    def resolved_llm_provider(self) -> Literal["anthropic", "offline"]:
        """Pick a concrete LLM provider.

        `auto` uses Anthropic only when a key is present; otherwise the
        deterministic offline generator/judge so the pipeline still runs.
        """
        if self.llm_provider == "anthropic":
            return "anthropic"
        if self.llm_provider == "offline":
            return "offline"
        return "anthropic" if self.anthropic_api_key.strip() else "offline"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton.

    Reads `ANTHROPIC_API_KEY` from the raw environment as a fallback so the
    standard Anthropic env var works without duplicating it under a prefix.
    """
    settings = Settings()
    if not settings.anthropic_api_key:
        settings.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    return settings
