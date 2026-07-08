"""FastAPI service.

Endpoints:
  POST /ask          — structured, cited answer with confidence + observability
  GET  /health       — liveness + chunk count
  GET  /admin/stats  — aggregate stats, recent queries, and a time series
  GET  /metrics      — Prometheus exposition
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from ..agent.graph import answer_question, build_default_deps
from ..config import get_settings
from ..models import AnswerResponse
from ..observability import get_logger
from ..observability.metrics import incr, render_metrics

logger = get_logger("uae_copilot.api")

# Dependencies (retriever + LLM) are expensive to build, so build once.
_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        _state["deps"] = build_default_deps(settings)
        logger.info("startup: dependencies built", extra={"provider": settings.resolved_llm_provider})
    except Exception as exc:  # pragma: no cover
        logger.error("startup: failed to build dependencies", extra={"error": str(exc)})
        _state["deps"] = None
    yield
    _state.clear()


app = FastAPI(title="UAE Compliance Copilot", version="0.1.0", lifespan=lifespan)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/ask", response_model=AnswerResponse)
def ask(req: AskRequest) -> AnswerResponse:
    incr("requests_total")
    deps = _state.get("deps")
    if deps is None:
        incr("errors_total")
        raise HTTPException(status_code=503, detail="Service not ready (database unavailable).")
    started = time.perf_counter()
    try:
        response = answer_question(req.question, deps=deps, persist=True)
    except Exception as exc:
        incr("errors_total")
        logger.error("ask: pipeline error", extra={"error": str(exc), "question": req.question})
        raise HTTPException(status_code=500, detail="Internal error answering question.") from exc
    logger.info(
        "ask: answered",
        extra={
            "request_id": response.request_id,
            "confidence": response.confidence,
            "covered": response.covered_by_corpus,
            "grounded": response.grounded,
            "guardrail_passed": response.guardrail.passed if response.guardrail else None,
            "total_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "cost_usd": response.cost_usd,
            "n_citations": len(response.citations),
        },
    )
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    from .. import db

    settings = get_settings()
    info: dict[str, Any] = {
        "status": "ok",
        "llm_provider": settings.resolved_llm_provider,
        "embedding_provider": settings.embedding_provider,
    }
    try:
        info["chunks"] = db.count_chunks()
    except Exception as exc:
        info["status"] = "degraded"
        info["db_error"] = str(exc)
    return info


@app.get("/admin/stats")
def admin_stats() -> dict[str, Any]:
    from .. import db

    try:
        return {
            "stats": db.query_log_stats(),
            "recent": db.recent_queries(limit=25),
            "timeseries": db.latency_cost_timeseries(limit=200),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Stats unavailable: {exc}") from exc


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return render_metrics()
