# UAE Compliance Copilot — Evaluation Report

_Generated 2026-07-08 15:37 UTC · 70 questions (56 in-corpus, 14 out-of-corpus) · LLM provider: `offline` · Judge: offline lexical heuristic_

## Headline metrics

| Metric | Value |
| --- | --- |
| Retrieval precision@1 (top chunk correct) | 85.7% |
| Retrieval hit@3 | 96.4% |
| Retrieval recall@k | 97.3% |
| Retrieval MRR | 0.912 |
| Answer correctness (mean, 1–5) | 4.39 |
| Faithfulness — guardrail pass rate | 100.0% |
| Faithfulness — citation hallucination rate | 0.0% |
| Faithfulness — judge score (0–1) | 0.75 |
| Out-of-corpus refusal accuracy | 92.9% |
| False-refusal rate (in-corpus) | 3.6% |
| Coverage classification accuracy | 95.7% |
| Avg latency (retrieval / generation / total) | 27 / 0 / 30 ms |
| Avg cost / query | $0.000000 |

## Retrieval quality

_k = chunks passed to generation (top-5 single, up to 6 multi-part)._

| Metric | Value |
| --- | --- |
| Precision@1 (top retrieved chunk is a gold chunk) | 85.7% |
| Hit@3 (a gold chunk in top 3) | 96.4% |
| Recall@k (all gold chunks retrieved) | 97.3% |
| Mean Reciprocal Rank | 0.912 |
| Precision@k (strict) | 22.3% |

> Precision@k is low by construction: most questions have a single gold article but k≈5 chunks are passed to generation, capping precision@k near 1/k. Precision@1 and recall@k are the informative retrieval signals here.

## Answer correctness (LLM-as-judge, 1–5 rubric)

| Score | Count |
| --- | --- |
| 5 | 36 |
| 4 | 11 |
| 3 | 6 |
| 2 | 1 |
| 1 | 2 |

**Mean correctness: 4.39 / 5** over 56 in-corpus questions.

## Faithfulness

| Check | Value |
| --- | --- |
| Guardrail citation-trace pass rate | 100.0% |
| Citation hallucination rate | 0.0% |
| Judge faithfulness (0–1) | 0.75 |

## Refusal behaviour

| Metric | Value |
| --- | --- |
| Out-of-corpus questions correctly refused | 92.9% (14 questions) |
| In-corpus questions wrongly refused | 3.6% |
| Coverage classification accuracy (all questions) | 95.7% |

## By category

| Category | N | Precision@k | Recall@k | Correctness | Coverage acc |
| --- | --- | --- | --- | --- | --- |
| corporate_tax | 12 | 20.0% | 91.7% | 4.33 | 91.7% |
| labour | 24 | 19.9% | 100.0% | 4.67 | 100.0% |
| multi_part | 8 | 33.8% | 93.8% | 4.12 | 100.0% |
| out_of_corpus | 14 | 0.0% | 0.0% | 0.00 | 92.9% |
| vat | 12 | 21.7% | 100.0% | 4.08 | 91.7% |

## Methodology notes

- **Retrieval P/R@k** match a retrieved chunk to a golden `(document, article)` pair; these run fully offline and are independent of any LLM.
- **Faithfulness** is enforced primarily by the deterministic citation-trace guardrail: every citation in an answer must correspond to a chunk actually retrieved for that query. The judge score is a secondary entailment signal.
- **Correctness / judge faithfulness** were scored by the **offline lexical heuristic**. With `ANTHROPIC_API_KEY` set, the same call sites use Claude on the written 1–5 rubric; offline, a transparent lexical-overlap heuristic is used so the suite still runs.
- **Refusal** is decided by the grounding node's recall-dominant score against the grounding threshold, before any generation happens.
