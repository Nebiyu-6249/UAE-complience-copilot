"""LangGraph node implementations and the query-decomposition heuristic.

Nodes are pure functions of `(state, deps)`; `graph.py` wires them together and
injects the retriever / LLM / settings via `deps`. Keeping them dependency-
injected is what makes `test_agent.py` able to run the whole graph on a mocked
LLM with no database.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

from ..models import Answer, ScoredChunk, SubQuestion
from .prompts import NOT_COVERED_MESSAGE

if TYPE_CHECKING:  # avoid a runtime import cycle
    from ..config import Settings
    from ..llm import LLMClient
    from ..retrieval.retriever import HybridRetriever


@dataclass
class AgentDeps:
    """Runtime dependencies injected into every node."""

    retriever: "HybridRetriever"
    llm: "LLMClient"
    settings: "Settings"


class GraphState(TypedDict, total=False):
    question: str
    sub_questions: list[SubQuestion]
    is_multi: bool
    retrieved_union: list[ScoredChunk]
    top_score: float
    grounded: bool
    covered: bool
    answer: Answer
    guardrail: Any
    regenerated: bool
    input_tokens: int
    output_tokens: int
    model: str
    retrieval_ms: float
    generation_ms: float


# ---------------------------------------------------------------------------
# Query decomposition
# ---------------------------------------------------------------------------

_SPLIT_RE = re.compile(r"\s+and\s+|\s*&\s*|;\s*", re.IGNORECASE)
_TOPIC_WORDS = {
    "vat", "corporate", "tax", "registration", "register", "gratuity",
    "leave", "termination", "notice", "probation", "maternity", "sick",
    "overtime", "annual", "threshold", "deregister", "exemption", "wage",
    "working", "hours", "contract", "penalty", "return", "relief",
}
_VERB_WORDS = {
    "need", "register", "is", "are", "do", "does", "can", "get", "entitled",
    "apply", "pay", "deduct", "must", "should", "how", "what", "when", "have",
    "required", "receive", "calculate", "file", "claim",
}


def _has(words: set[str], text: str) -> bool:
    toks = set(re.findall(r"[a-z]+", text.lower()))
    return bool(toks & words)


def _stem_prefix(first_clause: str) -> str:
    """Drop the trailing topic tokens from the first clause to reuse as a stem.

    "do I need to register for VAT" -> "do I need to register for"
    """
    tokens = first_clause.split()
    while tokens and re.sub(r"[^a-z]", "", tokens[-1].lower()) in _TOPIC_WORDS:
        tokens.pop()
    return " ".join(tokens)


def decompose(question: str) -> list[str]:
    """Split a multi-part question into standalone sub-questions.

    A single-lookup question is returned unchanged. Multi-part questions like
    "do I need to register for VAT and corporate tax" become two retrievable
    sub-questions.
    """
    if not _SPLIT_RE.search(question):
        return [question]

    parts = [p.strip(" ?.") for p in _SPLIT_RE.split(question) if p.strip()]
    if len(parts) < 2:
        return [question]

    first = parts[0]
    stem = _stem_prefix(first)
    subs: list[str] = []
    for i, part in enumerate(parts):
        if i > 0 and not _has(_VERB_WORDS, part) and stem:
            subs.append(f"{stem} {part}".strip())
        else:
            subs.append(part)

    topical = [s for s in subs if _has(_TOPIC_WORDS, s)]
    return subs if len(topical) >= 2 else [question]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def analyze_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Classify single-lookup vs multi-part and decompose accordingly."""
    subs = decompose(state["question"])
    return {
        "sub_questions": [SubQuestion(question=s) for s in subs],
        "is_multi": len(subs) > 1,
    }


def retrieve_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Run hybrid retrieval for each sub-question and build a deduped union."""
    start = time.perf_counter()
    union: dict[int, ScoredChunk] = {}
    updated: list[SubQuestion] = []
    per_q = deps.settings.retrieval_top_k

    from ..retrieval.grounding import grounding_score

    for sub in state["sub_questions"]:
        results = deps.retriever.retrieve(sub.question, top_k=per_q)
        top = grounding_score(sub.question, results)
        grounded = top >= deps.settings.grounding_threshold
        updated.append(
            sub.model_copy(update={"retrieved": results, "grounded": grounded, "top_score": top})
        )
        for sc in results:
            prev = union.get(sc.chunk.id)
            if prev is None or sc.rerank_score > prev.rerank_score:
                union[sc.chunk.id] = sc

    ranked_union = sorted(union.values(), key=lambda s: s.rerank_score, reverse=True)
    cap = 6 if state.get("is_multi") else per_q
    top_score = max((s.top_score for s in updated), default=0.0)
    return {
        "sub_questions": updated,
        "retrieved_union": ranked_union[:cap],
        "top_score": top_score,
        "retrieval_ms": (time.perf_counter() - start) * 1000.0,
    }


def grounding_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Decide whether the retrieved material is strong enough to answer."""
    grounded = state.get("top_score", 0.0) >= deps.settings.grounding_threshold
    return {"grounded": grounded, "covered": grounded}


def not_covered_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Return an explicit refusal rather than letting the model guess."""
    return {
        "answer": Answer(answer=NOT_COVERED_MESSAGE, citations=[], confidence="low"),
        "covered": False,
        "generation_ms": 0.0,
    }


def generate_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Generate a grounded, cited answer from the retrieved chunks."""
    start = time.perf_counter()
    stricter = state.get("regenerated", False)
    result = deps.llm.generate(
        state["question"], state["retrieved_union"], stricter=stricter
    )
    return {
        "answer": result.answer,
        "input_tokens": state.get("input_tokens", 0) + result.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + result.output_tokens,
        "model": result.model,
        "generation_ms": state.get("generation_ms", 0.0) + (time.perf_counter() - start) * 1000.0,
    }


def guardrail_node(state: GraphState, deps: AgentDeps) -> GraphState:
    """Faithfulness check; downgrade to low confidence if it fails after a retry."""
    from ..guardrails.checks import check_faithfulness

    report = check_faithfulness(state["answer"], state["retrieved_union"])
    updates: GraphState = {"guardrail": report}

    if not report.passed and state.get("regenerated", False):
        # Second failure: keep the answer but flag it as low-confidence.
        answer = state["answer"].model_copy(
            update={
                "confidence": "low",
                "answer": state["answer"].answer
                + "\n\n(Note: automated faithfulness checks flagged part of this "
                "answer; treat it as low confidence and verify against the source.)",
            }
        )
        updates["answer"] = answer
    return updates


# ---------------------------------------------------------------------------
# Routing predicates
# ---------------------------------------------------------------------------


def route_after_grounding(state: GraphState) -> str:
    return "generate" if state.get("grounded") else "not_covered"


def route_after_guardrail(state: GraphState) -> str:
    report = state.get("guardrail")
    if report is not None and not report.passed and not state.get("regenerated", False):
        return "regenerate"
    return "done"
