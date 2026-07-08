"""Postgres + pgvector persistence layer.

Holds the chunk store (one row per chunk, with the embedding in a `vector`
column) and the `query_log` table backing the observability dashboard.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import get_settings
from .models import Chunk

# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    """Yield a pgvector-aware connection, committing on clean exit."""
    settings = get_settings()
    conn = psycopg.connect(settings.database_url)
    try:
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id                 SERIAL PRIMARY KEY,
    source_document    TEXT    NOT NULL,
    section_or_article TEXT    NOT NULL,
    page_number        INTEGER NOT NULL,
    chunk_index        INTEGER NOT NULL,
    content            TEXT    NOT NULL,
    tokens             INTEGER NOT NULL DEFAULT 0,
    embedding          VECTOR(__DIM__)
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (source_document);

CREATE TABLE IF NOT EXISTS query_log (
    id                SERIAL PRIMARY KEY,
    request_id        TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    question          TEXT NOT NULL,
    answer            TEXT NOT NULL,
    confidence        TEXT NOT NULL,
    grounded          BOOLEAN NOT NULL,
    covered_by_corpus BOOLEAN NOT NULL,
    guardrail_passed  BOOLEAN,
    citations         JSONB NOT NULL DEFAULT '[]'::jsonb,
    retrieved_chunk_ids INTEGER[] NOT NULL DEFAULT '{}',
    model             TEXT NOT NULL DEFAULT '',
    retrieval_ms      DOUBLE PRECISION NOT NULL DEFAULT 0,
    generation_ms     DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_ms          DOUBLE PRECISION NOT NULL DEFAULT 0,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    cost_usd          DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS query_log_created_idx ON query_log (created_at DESC);
"""


def init_schema(dim: int | None = None) -> None:
    """Create the chunk store and query log if they don't already exist."""
    settings = get_settings()
    dim = dim or settings.embedding_dim
    with connect() as conn:
        conn.execute(_SCHEMA.replace("__DIM__", str(dim)))


def reset_chunks() -> None:
    """Drop all chunks (used at the start of a fresh ingest)."""
    with connect() as conn:
        conn.execute("TRUNCATE chunks RESTART IDENTITY;")


def recreate_chunks(dim: int) -> None:
    """Drop and recreate the chunk table at a specific embedding dimension.

    The local TF-IDF+SVD embedder's dimension depends on corpus size, so ingest
    sets the `vector(dim)` column to whatever the fitted embedder produced.
    """
    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS chunks;")
        conn.execute(
            f"""
            CREATE TABLE chunks (
                id                 SERIAL PRIMARY KEY,
                source_document    TEXT    NOT NULL,
                section_or_article TEXT    NOT NULL,
                page_number        INTEGER NOT NULL,
                chunk_index        INTEGER NOT NULL,
                content            TEXT    NOT NULL,
                tokens             INTEGER NOT NULL DEFAULT 0,
                embedding          VECTOR({dim})
            );
            CREATE INDEX chunks_doc_idx ON chunks (source_document);
            """
        )


# ---------------------------------------------------------------------------
# Chunk store
# ---------------------------------------------------------------------------


def insert_chunks(
    rows: Sequence[dict[str, Any]], embeddings: np.ndarray
) -> None:
    """Bulk-insert chunk rows with their embeddings.

    `rows` items provide source_document / section_or_article / page_number /
    chunk_index / content / tokens; `embeddings[i]` is the vector for `rows[i]`.
    """
    if len(rows) != len(embeddings):
        raise ValueError("rows and embeddings length mismatch")
    with connect() as conn, conn.cursor() as cur:
        for row, vec in zip(rows, embeddings):
            cur.execute(
                """
                INSERT INTO chunks
                    (source_document, section_or_article, page_number,
                     chunk_index, content, tokens, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    row["source_document"],
                    row["section_or_article"],
                    row["page_number"],
                    row["chunk_index"],
                    row["content"],
                    row.get("tokens", 0),
                    np.asarray(vec, dtype=np.float32),
                ),
            )


def fetch_all_chunks() -> list[Chunk]:
    """Load every chunk (metadata + content, no embedding) into memory."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source_document, section_or_article, page_number,
                   chunk_index, content
            FROM chunks ORDER BY id
            """
        )
        return [
            Chunk(
                id=r[0],
                source_document=r[1],
                section_or_article=r[2],
                page_number=r[3],
                chunk_index=r[4],
                content=r[5],
            )
            for r in cur.fetchall()
        ]


def vector_search(query_embedding: np.ndarray, limit: int) -> list[tuple[int, float]]:
    """Return `(chunk_id, similarity)` for the nearest chunks by cosine distance.

    pgvector's `<=>` is cosine distance in [0, 2]; similarity = 1 - distance.
    """
    vec = np.asarray(query_embedding, dtype=np.float32)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, 1 - (embedding <=> %s) AS similarity
            FROM chunks
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (vec, vec, limit),
        )
        return [(int(r[0]), float(r[1])) for r in cur.fetchall()]


def count_chunks() -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        return int(cur.fetchone()[0])


# ---------------------------------------------------------------------------
# Query log (observability)
# ---------------------------------------------------------------------------


def insert_query_log(record: dict[str, Any]) -> None:
    """Persist one answered query for the observability dashboard."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_log
                (request_id, question, answer, confidence, grounded,
                 covered_by_corpus, guardrail_passed, citations,
                 retrieved_chunk_ids, model, retrieval_ms, generation_ms,
                 total_ms, input_tokens, output_tokens, cost_usd)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                record["request_id"],
                record["question"],
                record["answer"],
                record["confidence"],
                record["grounded"],
                record["covered_by_corpus"],
                record.get("guardrail_passed"),
                json.dumps(record.get("citations", [])),
                record.get("retrieved_chunk_ids", []),
                record.get("model", ""),
                record.get("retrieval_ms", 0.0),
                record.get("generation_ms", 0.0),
                record.get("total_ms", 0.0),
                record.get("input_tokens", 0),
                record.get("output_tokens", 0),
                record.get("cost_usd", 0.0),
            ),
        )


def query_log_stats() -> dict[str, Any]:
    """Aggregate stats over the query log for the /admin dashboard."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                count(*)                                              AS total,
                COALESCE(avg(total_ms), 0)                            AS avg_latency_ms,
                COALESCE(avg(cost_usd), 0)                            AS avg_cost_usd,
                COALESCE(sum(cost_usd), 0)                            AS total_cost_usd,
                COALESCE(avg(retrieval_ms), 0)                        AS avg_retrieval_ms,
                COALESCE(avg(generation_ms), 0)                       AS avg_generation_ms,
                COALESCE(avg((confidence = 'low')::int)::float, 0)    AS low_conf_rate,
                COALESCE(avg((NOT covered_by_corpus)::int)::float, 0) AS refusal_rate
            FROM query_log
            """
        )
        row = cur.fetchone()
        keys = [
            "total_queries",
            "avg_latency_ms",
            "avg_cost_usd",
            "total_cost_usd",
            "avg_retrieval_ms",
            "avg_generation_ms",
            "low_confidence_rate",
            "refusal_rate",
        ]
        stats = {k: (float(v) if v is not None else 0.0) for k, v in zip(keys, row)}
        stats["total_queries"] = int(stats["total_queries"])
        return stats


def recent_queries(limit: int = 25) -> list[dict[str, Any]]:
    """Return the most recent answered queries for the dashboard table."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT request_id, created_at, question, confidence, grounded,
                   covered_by_corpus, citations, total_ms, cost_usd, model
            FROM query_log
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        out: list[dict[str, Any]] = []
        for r in cur.fetchall():
            out.append(
                {
                    "request_id": r[0],
                    "created_at": r[1].isoformat(),
                    "question": r[2],
                    "confidence": r[3],
                    "grounded": r[4],
                    "covered_by_corpus": r[5],
                    "citations": r[6],
                    "total_ms": float(r[7]),
                    "cost_usd": float(r[8]),
                    "model": r[9],
                }
            )
        return out


def latency_cost_timeseries(limit: int = 200) -> list[dict[str, Any]]:
    """Per-query time series (oldest→newest) for the dashboard charts."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT created_at, total_ms, cost_usd,
                   (confidence = 'low') AS low_conf
            FROM (
                SELECT * FROM query_log ORDER BY created_at DESC LIMIT %s
            ) t
            ORDER BY created_at ASC
            """,
            (limit,),
        )
        return [
            {
                "created_at": r[0].isoformat(),
                "total_ms": float(r[1]),
                "cost_usd": float(r[2]),
                "low_confidence": bool(r[3]),
            }
            for r in cur.fetchall()
        ]
