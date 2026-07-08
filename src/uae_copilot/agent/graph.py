"""LangGraph assembly + the top-level pipeline entry point.

Graph shape:

    analyze → retrieve → grounding ─▶ not_covered ─▶ END
                                   └▶ generate → guardrail ─▶ END
                                                     └▶ regenerate → generate …

`answer_question` runs the graph, wraps the result in an `AnswerResponse` with
latency/token/cost observability, and (optionally) writes the query log row.
"""

from __future__ import annotations

import time
import uuid
from functools import partial

from langgraph.graph import END, START, StateGraph

from ..config import Settings, get_settings
from ..models import AnswerResponse
from ..pricing import cost_usd
from .nodes import (
    AgentDeps,
    GraphState,
    analyze_node,
    generate_node,
    grounding_node,
    guardrail_node,
    not_covered_node,
    retrieve_node,
    route_after_grounding,
    route_after_guardrail,
)


def build_app(deps: AgentDeps):
    """Compile the LangGraph state machine with dependencies bound in."""
    g: StateGraph = StateGraph(GraphState)

    g.add_node("analyze", partial(analyze_node, deps=deps))
    g.add_node("retrieve", partial(retrieve_node, deps=deps))
    g.add_node("grounding", partial(grounding_node, deps=deps))
    g.add_node("not_covered", partial(not_covered_node, deps=deps))
    g.add_node("generate", partial(generate_node, deps=deps))
    g.add_node("guardrail", partial(guardrail_node, deps=deps))
    g.add_node("regenerate", lambda state: {"regenerated": True})

    g.add_edge(START, "analyze")
    g.add_edge("analyze", "retrieve")
    g.add_edge("retrieve", "grounding")
    g.add_conditional_edges(
        "grounding", route_after_grounding,
        {"generate": "generate", "not_covered": "not_covered"},
    )
    g.add_edge("not_covered", END)
    g.add_edge("generate", "guardrail")
    g.add_conditional_edges(
        "guardrail", route_after_guardrail,
        {"regenerate": "regenerate", "done": END},
    )
    g.add_edge("regenerate", "generate")
    return g.compile()


def build_default_deps(settings: Settings | None = None) -> AgentDeps:
    """Construct production dependencies: pgvector retriever + configured LLM."""
    from ..llm import get_llm
    from ..retrieval.retriever import HybridRetriever

    settings = settings or get_settings()
    return AgentDeps(
        retriever=HybridRetriever.from_postgres(settings),
        llm=get_llm(settings),
        settings=settings,
    )


def answer_question(
    question: str,
    deps: AgentDeps | None = None,
    *,
    persist: bool = True,
) -> AnswerResponse:
    """Answer one question end-to-end and return the full response envelope."""
    deps = deps or build_default_deps()
    app = build_app(deps)

    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    final: GraphState = app.invoke({"question": question})
    total_ms = (time.perf_counter() - started) * 1000.0

    answer = final["answer"]
    model = final.get("model", "offline")
    input_tokens = final.get("input_tokens", 0)
    output_tokens = final.get("output_tokens", 0)
    covered = final.get("covered", False)

    response = AnswerResponse(
        question=question,
        answer=answer.answer,
        citations=answer.citations,
        confidence=answer.confidence,
        grounded=final.get("grounded", False),
        covered_by_corpus=covered,
        guardrail=final.get("guardrail"),
        sub_questions=[s.question for s in final.get("sub_questions", [])],
        retrieved_chunks=final.get("retrieved_union", []),
        request_id=request_id,
        retrieval_ms=round(final.get("retrieval_ms", 0.0), 2),
        generation_ms=round(final.get("generation_ms", 0.0), 2),
        total_ms=round(total_ms, 2),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost_usd(model, input_tokens, output_tokens), 6),
        model=model,
    )

    if persist:
        _persist(response)
    return response


def _persist(response: AnswerResponse) -> None:
    """Write the answered query to the observability log (best-effort)."""
    from .. import db

    try:
        db.insert_query_log(
            {
                "request_id": response.request_id,
                "question": response.question,
                "answer": response.answer,
                "confidence": response.confidence,
                "grounded": response.grounded,
                "covered_by_corpus": response.covered_by_corpus,
                "guardrail_passed": response.guardrail.passed if response.guardrail else None,
                "citations": [c.model_dump() for c in response.citations],
                "retrieved_chunk_ids": [sc.chunk.id for sc in response.retrieved_chunks],
                "model": response.model,
                "retrieval_ms": response.retrieval_ms,
                "generation_ms": response.generation_ms,
                "total_ms": response.total_ms,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": response.cost_usd,
            }
        )
    except Exception:
        # Observability must never break answering.
        pass
