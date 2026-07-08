#!/usr/bin/env python3
"""Evaluation harness — the core of this project.

Runs the full RAG pipeline against the hand-written golden set and computes:

  * Retrieval precision / recall @ k and MRR — did the right chunk get retrieved?
  * Faithfulness — (a) the deterministic citation-trace guardrail pass rate and
    the citation-hallucination rate; (b) a judge faithfulness score (Claude as
    judge when a key is present, else a transparent lexical heuristic).
  * Answer correctness vs the golden answers — LLM-as-judge on a written 1-5
    rubric (Claude, or the heuristic judge offline).
  * Refusal accuracy on the deliberately out-of-corpus questions.

Writes eval/results/report.md (numbers in tables) and eval/results/results.json.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uae_copilot.agent.graph import answer_question, build_default_deps  # noqa: E402
from uae_copilot.config import get_settings  # noqa: E402
from uae_copilot.llm import get_llm  # noqa: E402
from uae_copilot.models import AnswerResponse  # noqa: E402

HERE = os.path.dirname(__file__)
GOLDEN_PATH = os.path.join(HERE, "golden_set.jsonl")
RESULTS_DIR = os.path.join(HERE, "results")


def _article_num(section: str) -> str | None:
    m = re.search(r"\d+", section)
    return m.group(0) if m else None


def _relevant_keys(relevant: list[dict]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for r in relevant:
        num = _article_num(r["article"])
        if num:
            keys.add((r["document"].strip().lower(), num))
    return keys


def _retrieved_keys(resp: AnswerResponse) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for sc in resp.retrieved_chunks:
        num = _article_num(sc.chunk.section_or_article)
        keys.append((sc.chunk.source_document.strip().lower(), num or ""))
    return keys


@dataclass
class EvalRow:
    id: str
    category: str
    in_corpus: bool
    question: str
    covered: bool
    confidence: str
    guardrail_passed: bool | None
    hallucinated: int
    precision: float | None
    precision_at_1: float | None
    hit_at_3: float | None
    recall: float | None
    reciprocal_rank: float | None
    faithfulness: float | None
    correctness: float | None
    refusal_correct: bool | None
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    cost_usd: float
    model: str
    answer: str


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def evaluate() -> dict:
    settings = get_settings()
    deps = build_default_deps(settings)
    judge = get_llm(settings)  # Claude when keyed, else heuristic
    judge_kind = "Claude LLM-as-judge" if judge.provider == "anthropic" else "offline lexical heuristic"

    golden = [json.loads(line) for line in open(GOLDEN_PATH, encoding="utf-8")]
    rows: list[EvalRow] = []

    for g in golden:
        resp = answer_question(g["question"], deps=deps, persist=False)
        k = max(1, len(resp.retrieved_chunks))
        rel_keys = _relevant_keys(g["relevant"])
        ret_keys = _retrieved_keys(resp)

        precision = precision_at_1 = hit_at_3 = recall = rr = None
        if g["in_corpus"] and rel_keys:
            hits = [rk in rel_keys for rk in ret_keys]
            precision = sum(hits) / len(ret_keys) if ret_keys else 0.0
            precision_at_1 = 1.0 if (ret_keys and ret_keys[0] in rel_keys) else 0.0
            hit_at_3 = 1.0 if any(rk in rel_keys for rk in ret_keys[:3]) else 0.0
            found = {rk for rk in ret_keys if rk in rel_keys}
            recall = len(found) / len(rel_keys)
            rr = 0.0
            for rank, rk in enumerate(ret_keys, start=1):
                if rk in rel_keys:
                    rr = 1.0 / rank
                    break

        # Correctness + faithfulness only meaningful when we answered.
        correctness = faithfulness = None
        if g["in_corpus"]:
            correctness = judge.judge_correctness(
                g["question"], g["reference_answer"], resp.answer
            ).score
            if resp.covered_by_corpus:
                contexts = [sc.chunk.content for sc in resp.retrieved_chunks]
                faithfulness = judge.judge_faithfulness(resp.answer, contexts).score

        refusal_correct = None
        if not g["in_corpus"]:
            refusal_correct = not resp.covered_by_corpus

        rows.append(
            EvalRow(
                id=g["id"], category=g["category"], in_corpus=g["in_corpus"],
                question=g["question"], covered=resp.covered_by_corpus,
                confidence=resp.confidence,
                guardrail_passed=resp.guardrail.passed if resp.guardrail else None,
                hallucinated=len(resp.guardrail.hallucinated_citations) if resp.guardrail else 0,
                precision=precision, precision_at_1=precision_at_1, hit_at_3=hit_at_3,
                recall=recall, reciprocal_rank=rr,
                faithfulness=faithfulness, correctness=correctness,
                refusal_correct=refusal_correct,
                retrieval_ms=resp.retrieval_ms, generation_ms=resp.generation_ms,
                total_ms=resp.total_ms, cost_usd=resp.cost_usd, model=resp.model,
                answer=resp.answer,
            )
        )

    return _aggregate(rows, judge_kind, settings)


def _aggregate(rows: list[EvalRow], judge_kind: str, settings) -> dict:
    in_rows = [r for r in rows if r.in_corpus]
    out_rows = [r for r in rows if not r.in_corpus]
    answered = [r for r in in_rows if r.covered]

    retrieval = {
        "precision_at_1": _mean([r.precision_at_1 for r in in_rows if r.precision_at_1 is not None]),
        "hit_at_3": _mean([r.hit_at_3 for r in in_rows if r.hit_at_3 is not None]),
        "recall_at_k": _mean([r.recall for r in in_rows if r.recall is not None]),
        "precision_at_k": _mean([r.precision for r in in_rows if r.precision is not None]),
        "mrr": _mean([r.reciprocal_rank for r in in_rows if r.reciprocal_rank is not None]),
        "k_note": "k = chunks passed to generation (top-5 single, up to 6 multi-part)",
    }

    guardrail_answered = [r for r in answered if r.guardrail_passed is not None]
    faithfulness = {
        "guardrail_pass_rate": _mean([1.0 if r.guardrail_passed else 0.0 for r in guardrail_answered]),
        "citation_hallucination_rate": _mean([1.0 if r.hallucinated > 0 else 0.0 for r in guardrail_answered]),
        "judge_faithfulness": _mean([r.faithfulness for r in answered if r.faithfulness is not None]),
    }

    corr_scores = [r.correctness for r in in_rows if r.correctness is not None]
    dist = {str(s): sum(1 for c in corr_scores if round(c) == s) for s in range(1, 6)}
    correctness = {
        "mean_score_1_5": _mean(corr_scores),
        "distribution": dist,
        "n": len(corr_scores),
    }

    refusal = {
        "out_of_corpus_refusal_accuracy": _mean([1.0 if r.refusal_correct else 0.0 for r in out_rows]),
        "n_out_of_corpus": len(out_rows),
        "false_refusal_rate": _mean([0.0 if r.covered else 1.0 for r in in_rows]),
        "coverage_classification_accuracy": _mean(
            [1.0 if (r.covered == r.in_corpus) else 0.0 for r in rows]
        ),
    }

    perf = {
        "avg_retrieval_ms": _mean([r.retrieval_ms for r in rows]),
        "avg_generation_ms": _mean([r.generation_ms for r in rows]),
        "avg_total_ms": _mean([r.total_ms for r in rows]),
        "avg_cost_usd": round(_mean([r.cost_usd for r in rows]), 6),
    }

    by_cat: dict[str, dict] = {}
    for cat in sorted({r.category for r in rows}):
        cr = [r for r in rows if r.category == cat]
        ci = [r for r in cr if r.in_corpus]
        by_cat[cat] = {
            "n": len(cr),
            "precision_at_k": _mean([r.precision for r in ci if r.precision is not None]),
            "recall_at_k": _mean([r.recall for r in ci if r.recall is not None]),
            "correctness": _mean([r.correctness for r in ci if r.correctness is not None]),
            "coverage_acc": _mean([1.0 if (r.covered == r.in_corpus) else 0.0 for r in cr]),
        }

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "n_questions": len(rows),
            "n_in_corpus": len(in_rows),
            "n_out_of_corpus": len(out_rows),
            "llm_provider": settings.resolved_llm_provider,
            "generation_model": rows[0].model if rows else "",
            "judge": judge_kind,
        },
        "retrieval": retrieval,
        "faithfulness": faithfulness,
        "correctness": correctness,
        "refusal": refusal,
        "performance": perf,
        "by_category": by_cat,
        "rows": [r.__dict__ for r in rows],
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def write_report(results: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    m, ret, fa = results["meta"], results["retrieval"], results["faithfulness"]
    corr, ref, perf = results["correctness"], results["refusal"], results["performance"]

    lines: list[str] = []
    lines.append("# UAE Compliance Copilot — Evaluation Report\n")
    lines.append(
        f"_Generated {m['generated_at']} · {m['n_questions']} questions "
        f"({m['n_in_corpus']} in-corpus, {m['n_out_of_corpus']} out-of-corpus) · "
        f"LLM provider: `{m['llm_provider']}` · Judge: {m['judge']}_\n"
    )

    lines.append("## Headline metrics\n")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Retrieval precision@1 (top chunk correct) | {_pct(ret['precision_at_1'])} |")
    lines.append(f"| Retrieval hit@3 | {_pct(ret['hit_at_3'])} |")
    lines.append(f"| Retrieval recall@k | {_pct(ret['recall_at_k'])} |")
    lines.append(f"| Retrieval MRR | {ret['mrr']:.3f} |")
    lines.append(f"| Answer correctness (mean, 1–5) | {corr['mean_score_1_5']:.2f} |")
    lines.append(f"| Faithfulness — guardrail pass rate | {_pct(fa['guardrail_pass_rate'])} |")
    lines.append(f"| Faithfulness — citation hallucination rate | {_pct(fa['citation_hallucination_rate'])} |")
    lines.append(f"| Faithfulness — judge score (0–1) | {fa['judge_faithfulness']:.2f} |")
    lines.append(f"| Out-of-corpus refusal accuracy | {_pct(ref['out_of_corpus_refusal_accuracy'])} |")
    lines.append(f"| False-refusal rate (in-corpus) | {_pct(ref['false_refusal_rate'])} |")
    lines.append(f"| Coverage classification accuracy | {_pct(ref['coverage_classification_accuracy'])} |")
    lines.append(f"| Avg latency (retrieval / generation / total) | {perf['avg_retrieval_ms']:.0f} / {perf['avg_generation_ms']:.0f} / {perf['avg_total_ms']:.0f} ms |")
    lines.append(f"| Avg cost / query | ${perf['avg_cost_usd']:.6f} |\n")

    lines.append("## Retrieval quality\n")
    lines.append(f"_{ret['k_note']}._\n")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Precision@1 (top retrieved chunk is a gold chunk) | {_pct(ret['precision_at_1'])} |")
    lines.append(f"| Hit@3 (a gold chunk in top 3) | {_pct(ret['hit_at_3'])} |")
    lines.append(f"| Recall@k (all gold chunks retrieved) | {_pct(ret['recall_at_k'])} |")
    lines.append(f"| Mean Reciprocal Rank | {ret['mrr']:.3f} |")
    lines.append(f"| Precision@k (strict) | {_pct(ret['precision_at_k'])} |\n")
    lines.append(
        "> Precision@k is low by construction: most questions have a single gold "
        "article but k≈5 chunks are passed to generation, capping precision@k near "
        "1/k. Precision@1 and recall@k are the informative retrieval signals here.\n"
    )

    lines.append("## Answer correctness (LLM-as-judge, 1–5 rubric)\n")
    lines.append("| Score | Count |")
    lines.append("| --- | --- |")
    for s in range(5, 0, -1):
        lines.append(f"| {s} | {corr['distribution'].get(str(s), 0)} |")
    lines.append(f"\n**Mean correctness: {corr['mean_score_1_5']:.2f} / 5** over {corr['n']} in-corpus questions.\n")

    lines.append("## Faithfulness\n")
    lines.append("| Check | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Guardrail citation-trace pass rate | {_pct(fa['guardrail_pass_rate'])} |")
    lines.append(f"| Citation hallucination rate | {_pct(fa['citation_hallucination_rate'])} |")
    lines.append(f"| Judge faithfulness (0–1) | {fa['judge_faithfulness']:.2f} |\n")

    lines.append("## Refusal behaviour\n")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Out-of-corpus questions correctly refused | {_pct(ref['out_of_corpus_refusal_accuracy'])} ({ref['n_out_of_corpus']} questions) |")
    lines.append(f"| In-corpus questions wrongly refused | {_pct(ref['false_refusal_rate'])} |")
    lines.append(f"| Coverage classification accuracy (all questions) | {_pct(ref['coverage_classification_accuracy'])} |\n")

    lines.append("## By category\n")
    lines.append("| Category | N | Precision@k | Recall@k | Correctness | Coverage acc |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for cat, c in results["by_category"].items():
        lines.append(
            f"| {cat} | {c['n']} | {_pct(c['precision_at_k'])} | {_pct(c['recall_at_k'])} "
            f"| {c['correctness']:.2f} | {_pct(c['coverage_acc'])} |"
        )
    lines.append("")

    lines.append("## Methodology notes\n")
    lines.append(
        "- **Retrieval P/R@k** match a retrieved chunk to a golden `(document, article)` "
        "pair; these run fully offline and are independent of any LLM.\n"
        "- **Faithfulness** is enforced primarily by the deterministic citation-trace "
        "guardrail: every citation in an answer must correspond to a chunk actually "
        "retrieved for that query. The judge score is a secondary entailment signal.\n"
        f"- **Correctness / judge faithfulness** were scored by the **{m['judge']}**. With "
        "`ANTHROPIC_API_KEY` set, the same call sites use Claude on the written 1–5 rubric; "
        "offline, a transparent lexical-overlap heuristic is used so the suite still runs.\n"
        "- **Refusal** is decided by the grounding node's recall-dominant score against the "
        "grounding threshold, before any generation happens.\n"
    )

    report = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(RESULTS_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    print("Running evaluation over the golden set ...")
    results = evaluate()
    write_report(results)
    m = results["meta"]
    print(f"\n  Questions: {m['n_questions']} | Judge: {m['judge']}")
    print(f"  Retrieval  P@1={_pct(results['retrieval']['precision_at_1'])}  "
          f"hit@3={_pct(results['retrieval']['hit_at_3'])}  "
          f"R@k={_pct(results['retrieval']['recall_at_k'])}  MRR={results['retrieval']['mrr']:.3f}")
    print(f"  Correctness mean={results['correctness']['mean_score_1_5']:.2f}/5")
    print(f"  Guardrail pass={_pct(results['faithfulness']['guardrail_pass_rate'])}  "
          f"hallucination={_pct(results['faithfulness']['citation_hallucination_rate'])}")
    print(f"  Refusal acc={_pct(results['refusal']['out_of_corpus_refusal_accuracy'])}  "
          f"coverage acc={_pct(results['refusal']['coverage_classification_accuracy'])}")
    print(f"\n  Report -> {os.path.join(RESULTS_DIR, 'report.md')}")


if __name__ == "__main__":
    main()
