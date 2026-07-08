"""Full graph run on a mocked LLM — checks the structured output shape."""

from __future__ import annotations

from uae_copilot.agent.graph import answer_question
from uae_copilot.agent.nodes import AgentDeps, decompose
from uae_copilot.config import get_settings
from uae_copilot.llm import GenerationResult, JudgeResult
from uae_copilot.models import Answer, Citation, ScoredChunk


class MockLLM:
    """Deterministic mock implementing the LLMClient protocol."""

    provider = "mock"
    model = "mock-model"

    def generate(self, question: str, chunks: list[ScoredChunk], stricter: bool = False) -> GenerationResult:
        top = chunks[0].chunk
        citations = [Citation(document=top.source_document, section=top.section_or_article, page=top.page_number)]
        # Echo a chunk sentence so the faithfulness guardrail can verify support.
        answer = Answer(answer=top.content, citations=citations, confidence="high")
        return GenerationResult(answer=answer, input_tokens=12, output_tokens=34, model=self.model)

    def judge_correctness(self, question: str, gold: str, predicted: str) -> JudgeResult:
        return JudgeResult(score=5.0)

    def judge_faithfulness(self, answer: str, contexts: list[str]) -> JudgeResult:
        return JudgeResult(score=1.0)


def _deps(retriever) -> AgentDeps:
    return AgentDeps(retriever=retriever, llm=MockLLM(), settings=get_settings())


def test_structured_output_shape(retriever) -> None:
    resp = answer_question("What is the VAT registration threshold?", deps=_deps(retriever), persist=False)

    assert isinstance(resp.answer, str) and resp.answer
    assert resp.confidence in {"high", "medium", "low"}
    assert isinstance(resp.citations, list) and resp.citations
    for c in resp.citations:
        assert isinstance(c, Citation)
        assert c.document and c.section and isinstance(c.page, int)
    assert resp.covered_by_corpus is True
    assert resp.guardrail is not None and resp.guardrail.passed is True
    assert resp.retrieved_chunks
    assert resp.model == "mock-model"
    assert resp.request_id


def test_out_of_corpus_refusal(retriever) -> None:
    resp = answer_question("How do I bake a chocolate cake?", deps=_deps(retriever), persist=False)
    assert resp.covered_by_corpus is False
    assert resp.confidence == "low"
    assert "not covered" in resp.answer.lower() or "outside" in resp.answer.lower()
    assert resp.citations == []


def test_multi_part_decomposition(retriever) -> None:
    resp = answer_question(
        "Do I need to register for VAT and corporate tax?", deps=_deps(retriever), persist=False
    )
    assert len(resp.sub_questions) == 2
    assert resp.covered_by_corpus is True


def test_decompose_single_vs_multi() -> None:
    assert decompose("What is the VAT rate?") == ["What is the VAT rate?"]
    subs = decompose("do I need to register for VAT and corporate tax")
    assert len(subs) == 2
    assert any("vat" in s.lower() for s in subs)
    assert any("corporate" in s.lower() for s in subs)
