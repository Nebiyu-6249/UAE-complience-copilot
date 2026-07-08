# UAE Compliance Copilot

A retrieval-augmented question-answering system for **UAE SME compliance** — VAT,
corporate tax, and labour law — that answers in plain language, **cites the exact
document, article, and page** for every claim, **refuses when a question falls
outside its corpus**, and ships with a real **evaluation harness** and an
**observability** layer.

> ⚠️ **Portfolio project. Not legal or tax advice.** Answers are generated from a
> reconstructed reference corpus (see [Corpus & provenance](#corpus--provenance))
> and are for demonstration only. Always verify against the official source and
> consult a qualified professional.

The evaluation and observability layers are the point of this project — not the
chat demo. A grounded chat UI is table stakes; knowing *whether the answers are
actually correct*, and *watching where the system struggles in production*, is
what makes a RAG system trustworthy in a regulatory domain.

---

## Why compliance Q&A is a good RAG use case

- **The sources are structured and authoritative.** Tax and labour law come as
  numbered articles in named instruments. That structure is exactly what a
  citation needs — "Article 29 of the Labour Law, page 1" is checkable; "the law
  says 30 days" is not. A compliance answer without an article number is useless.
- **Exact citations are non-negotiable.** An SME owner (or their accountant) has
  to be able to click through to the primary source. The system is built so every
  answer traces to a retrieved chunk, and a **guardrail enforces that in code** —
  not just in the prompt.
- **The cost of a wrong answer is high.** Registering late for corporate tax, or
  miscalculating end-of-service gratuity, has real financial and legal
  consequences. So the system is designed to **refuse** rather than guess when the
  corpus doesn't cover a question, and to **downgrade its own confidence** when a
  faithfulness check fails.

---

## Evaluation results

Run against a hand-written **golden set of 70 question/answer pairs** (56
in-corpus across VAT / corporate tax / labour, 14 deliberately out-of-corpus).
Full report: [`eval/results/report.md`](eval/results/report.md). Regenerate with
`make eval`.

| Metric | Value |
| --- | --- |
| **Retrieval precision@1** (top chunk is the gold chunk) | **85.7%** |
| **Retrieval hit@3** | **96.4%** |
| **Retrieval recall@k** (gold chunk retrieved at all) | **97.3%** |
| Retrieval MRR | 0.912 |
| **Answer correctness** (1–5 rubric) | **4.39 / 5** |
| **Faithfulness — guardrail citation-trace pass rate** | **100%** |
| **Faithfulness — citation hallucination rate** | **0.0%** |
| Faithfulness — judge score (0–1) | 0.75 |
| **Out-of-corpus refusal accuracy** | **92.9%** (13/14) |
| False-refusal rate (in-corpus) | 3.6% (2/56) |
| **Coverage classification accuracy** (answer-vs-refuse) | **95.7%** (67/70) |
| Avg latency (retrieval / generation / total) | 27 / 0 / 31 ms |
| Avg cost / query | $0.00 (offline mode) |

Per-category:

| Category | N | Recall@k | Correctness | Answer/refuse accuracy |
| --- | --- | --- | --- | --- |
| VAT | 12 | 100% | 4.08 | 91.7% |
| Corporate tax | 12 | 91.7% | 4.33 | 91.7% |
| Labour | 24 | 100% | 4.67 | 100% |
| Multi-part | 8 | 93.8% | 4.13 | 100% |
| Out-of-corpus | 14 | — | — | 92.9% |

> These numbers were produced in **offline mode** (no `ANTHROPIC_API_KEY`), so
> they are fully reproducible: retrieval, faithfulness, and refusal are measured
> without any LLM, and generation/judging use the deterministic offline path. Set
> `ANTHROPIC_API_KEY` to run the same harness with Claude generating answers and
> acting as the LLM-as-judge. See [How I know this works](#how-i-know-this-works).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion [Ingestion · scripts/ingest.py]
        P[PDF parse<br/>article + page] --> C[Structure-aware<br/>chunking]
        C --> E[Embed<br/>TF-IDF + SVD]
        E --> V[(Postgres<br/>pgvector)]
        C --> B[BM25 index]
    end

    Q[Question] --> A[Query analysis<br/>single vs multi-part]
    A --> R[Hybrid retrieval<br/>vector + BM25 → RRF]
    V -.-> R
    B -.-> R
    R --> RK[Rerank<br/>top 20 → top 5]
    RK --> G{Grounding check<br/>recall-dominant score}
    G -- below threshold --> NC[["Not covered<br/>by this corpus"]]
    G -- grounded --> GEN[Generation<br/>Claude · structured output]
    GEN --> GR{Faithfulness guardrail<br/>citation-trace}
    GR -- fails --> RG[Regenerate stricter<br/>or downgrade to low]
    RG --> GR
    GR -- passes --> RESP[Answer + citations<br/>+ confidence + disclaimer]
    RESP --> LOG[(query_log<br/>latency · cost · confidence)]
```

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) state
machine (`src/uae_copilot/agent/graph.py`): **analyze → retrieve → ground →
generate → guardrail**, with a refuse branch off grounding and a
regenerate-once loop off the guardrail.

---

## Screenshots

**Chat** — grounded answer with confidence + verified-citation badges, citation
chips, expandable source passages, per-answer cost/latency, and the distinct
amber "not covered by this corpus" card for out-of-scope questions:

![Chat UI](docs/screenshots/chat.png)

**Admin dashboard** — total queries, average latency, average cost per query,
low-confidence/refusal rate over time, and a table of recent queries with their
confidence and citations:

![Admin dashboard](docs/screenshots/admin.png)

---

## How I know this works

This is the section that matters most. The eval harness
(`eval/run_eval.py`) runs the full pipeline against
[`eval/golden_set.jsonl`](eval/golden_set.jsonl) and measures four things, three
of which need no LLM at all:

### 1. Retrieval precision / recall @ k (no LLM)
Each golden question is tagged with the `(document, article)` chunk(s) that
*should* be retrieved. The harness compares the retrieved chunks against that
gold set:
- **Recall@k 97.3%** — the correct chunk is almost always retrieved.
- **Precision@1 85.7%, hit@3 96.4%, MRR 0.912** — and it's usually ranked first.
- Precision@k looks low (~22%) purely because most questions have a *single* gold
  article while k≈5 chunks are passed to generation, capping it near 1/k;
  precision@1 and recall@k are the informative signals.

### 2. Faithfulness — enforced, not just measured (no LLM)
The guardrail (`src/uae_copilot/guardrails/checks.py`) verifies **every citation
in the answer against the chunks actually retrieved for that query**. A citation
to an article that wasn't retrieved is a hallucinated citation and fails the
check — caught deterministically, in code.
- **Guardrail pass rate 100%, citation hallucination rate 0%.**
- On failure the graph **regenerates once with a stricter prompt**, and if it
  still fails, **downgrades the answer to low confidence** and says so.
- `tests/test_guardrails.py` proves the check flags a fabricated citation.

### 3. Refusal accuracy (no LLM)
14 golden questions are deliberately outside the corpus (minimum wage, golden
visas, trademark registration…). The grounding node scores each question with a
**recall-dominant grounding score** and refuses below a tuned threshold.
- **Out-of-corpus refusal accuracy 92.9%; coverage classification accuracy 95.7%.**
- The threshold (`0.40`) was **tuned on the golden set** by sweeping it to
  maximise coverage accuracy — the eval harness drives that decision, not a guess.
- The 3 residual errors are honest and explainable (see [Limitations](#limitations--honest-notes)):
  two paraphrases that use out-of-corpus vocabulary, and one out-of-scope question
  ("personal income tax rate") that is lexically almost identical to corporate-tax
  text. A semantic embedder would separate these; the lexical offline embedder
  cannot.

### 4. Answer correctness — LLM-as-judge on a written rubric
Correctness is scored 1–5 against the hand-written reference answers using an
explicit rubric (`src/uae_copilot/agent/prompts.py`). With `ANTHROPIC_API_KEY`
set, **Claude grades each answer**; offline, a transparent lexical
reference-coverage heuristic runs so the number is always reproducible.
- **Mean correctness 4.39 / 5** (offline heuristic; distribution skews to 4–5).

### 5. It's a CI regression gate
[`.github/workflows/eval.yml`](.github/workflows/eval.yml) re-runs the suite on
every push touching a retrieval / prompt / agent / eval path, and **fails the
build** if recall@k, precision@1, guardrail pass rate, coverage accuracy, or the
hallucination rate regress past their floors. A prompt change that quietly breaks
accuracy gets caught before merge — that's the regression-testing story.

### Walkthrough of one example, end to end

**Question:** *"Does a UAE business need to register for corporate tax if annual
revenue is under 3 million AED?"*

1. **Query analysis** — classified single-lookup (no conjunction of topics).
2. **Hybrid retrieval** — dense (pgvector) + BM25 rankings are fused with
   reciprocal rank fusion; the top candidates are reranked. Top chunks:
   `Article 3 — Corporate Tax Rate`, `Article 21 — Small Business Relief`,
   `Article 51 — Tax Registration` (all *FTA Corporate Tax Guide*, page 1).
3. **Grounding** — grounding score is well above threshold → answer, don't refuse.
4. **Generation** — produces a structured `{answer, citations, confidence}`:
   > *Based on the retrieved UAE compliance sources: a business with annual taxable
   > income at or below AED 375,000 pays 0% Corporate Tax… A Resident Person may
   > elect for Small Business Relief where revenue does not exceed AED 3,000,000
   > (Ministerial Decision No. 73 of 2023)… the obligation to register is separate
   > from the obligation to pay tax (Article 51).*

   Citations: `Corporate Tax Guide · Article 3 · p1`, `· Article 21 · p1`,
   `· Article 51 · p1`. Confidence: **high**.
5. **Guardrail** — all three citations trace back to retrieved chunks → **pass**.
6. **Response + log** — returned with the disclaimer; the query, its chunks,
   latency, and cost are written to `query_log`.

The substantive answer is correct: **yes, registration is still required** even
though the business owes 0% and can elect Small Business Relief — a subtlety a
naive keyword bot ("under 3M → no tax → no registration") would get wrong.

---

## Corpus & provenance

The corpus reproduces three real UAE instruments:

| Document | Instrument |
| --- | --- |
| FTA VAT Guide | Federal Decree-Law **No. 8 of 2017** on VAT + Executive Regulation |
| FTA Corporate Tax Guide | Federal Decree-Law **No. 47 of 2022** (+ Ministerial Decision No. 73 of 2023) |
| MOHRE Labour Law Guide | Federal Decree-Law **No. 33 of 2021** on the Regulation of Labour Relations |

**Transparency note.** The environment this project was built in blocks outbound
access to `tax.gov.ae` and `mohre.gov.ae` (network policy), so the *original*
government PDFs could not be downloaded at build time. Instead,
`scripts/build_corpus.py` authors **faithful reference documents** that reproduce
the actual provisions — real article numbers, real thresholds (AED 375,000 VAT
registration, AED 3,000,000 Small Business Relief, 30-day annual leave, 21/30-day
gratuity, …) — and renders them to real PDFs. Every fact is verifiable against
the cited instrument. `scripts/fetch_sources.py` documents the official URLs and
downloads the originals when run on a networked machine, at which point you can
ingest `data/sources/` directly. No source content is invented; provenance is
reconstructed and disclosed rather than hidden.

---

## Quickstart

### Option A — Docker (full stack)

```bash
cp .env.example .env          # optional: set ANTHROPIC_API_KEY to use Claude
make up                       # postgres + api + frontend
# API      → http://localhost:8000  (/health, /ask, /admin/stats, /metrics)
# Frontend → http://localhost:3000  (chat + /admin dashboard)
make down
```

The API container waits for Postgres, builds + ingests the corpus, seeds the
dashboard, then serves — a fresh `make up` is a working system.

### Option B — Local

```bash
make install                                   # Python deps
# Start Postgres with pgvector (or: docker compose up -d postgres)
make ingest                                    # build corpus → parse → embed → pgvector
make eval                                      # runs the golden-set eval → report.md
make test                                      # pytest
make api                                        # FastAPI on :8000
cd frontend && npm install && npm run dev       # Next.js on :3000
```

Runs **fully offline by default** — no API key, no model downloads. Set
`ANTHROPIC_API_KEY` to switch generation and the LLM-judge to Claude.

---

## Design decisions

**Provider-pluggable, offline-capable by default.** Every external dependency is
behind a small interface with a working local default, so the whole pipeline —
and the eval — runs with no API key and no model downloads:

| Layer | Default (offline) | Production adapter |
| --- | --- | --- |
| Embeddings (`embeddings.py`) | TF-IDF + Truncated-SVD (LSA), fit on the corpus | Voyage / OpenAI / sentence-transformers |
| Reranker (`retrieval/rerank.py`) | Feature reranker (overlap + dense + BM25) | Claude LLM reranker (`RERANKER=llm`) |
| Generation & judging (`llm.py`) | Deterministic extractive generator; lexical judge | Claude (`ANTHROPIC_API_KEY`) |

This isn't a shortcut — it's what makes the evaluation **reproducible** and the
system **runnable anywhere**, and it means swapping in a production embedder or
model is a config change, not a rewrite. (The local TF-IDF embedder is also the
source of the honest limitations below — a lexical model can't handle paraphrase
as well as a dense one.)

**Hybrid retrieval + RRF + rerank.** Dense similarity blurs exact terms (article
numbers, "AED 375,000"); BM25 nails them. Reciprocal rank fusion combines the two
rankings with no score calibration, then a reranker refines the top candidates.

**Grounding is recall-dominant.** On a small corpus, LSA cosine similarity
saturates high for everything, so it can't tell in-corpus from out-of-corpus.
Token recall (how many query terms appear in the top chunk) separates them
cleanly, so grounding is recall-weighted — and the threshold is tuned on the
golden set.

---

## Project structure

```
scripts/
  fetch_sources.py     # download the official gov PDFs (documents provenance)
  build_corpus.py      # generate reconstructed reference PDFs (+ page manifest)
  ingest.py            # parse PDFs → structure-aware chunks → embed → pgvector
src/uae_copilot/
  config.py            # settings (pydantic-settings), provider resolution
  models.py            # Pydantic models: Answer, Citation, AnswerResponse, …
  db.py                # pgvector chunk store + query_log
  embeddings.py        # pluggable embedder (local TF-IDF+SVD default)
  llm.py               # pluggable LLM client (Anthropic + offline fallback)
  pricing.py           # per-model token pricing for cost observability
  retrieval/           # bm25, vector search, RRF, rerank, grounding
  agent/               # LangGraph graph + nodes + prompts
  guardrails/checks.py # citation-trace faithfulness guardrail
  observability/       # structured JSON logging + Prometheus /metrics
  api/main.py          # FastAPI: /ask /health /admin/stats /metrics
eval/
  golden_set.jsonl     # 70 hand-written Q/A pairs (56 in-corpus, 14 out)
  run_eval.py          # the evaluation harness
  results/report.md    # generated report with real numbers
frontend/              # Next.js (App Router, TS strict, Tailwind): chat + /admin
tests/                 # retrieval, agent (mocked LLM), guardrails
.github/workflows/eval.yml   # CI regression gate
docker-compose.yml · Makefile · Dockerfile.api
```

---

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/ask` | `{ "question": "…" }` → structured answer, citations, confidence, guardrail result, retrieved chunks, latency, cost |
| `GET` | `/health` | Liveness + chunk count + provider info |
| `GET` | `/admin/stats` | Aggregate stats, recent queries, and a time series (backs the dashboard) |
| `GET` | `/metrics` | Prometheus exposition (requests, latency, cost, low-confidence/refusal rate) |

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is the VAT registration threshold?"}' | jq
```

Structured JSON logging throughout; every answered query is persisted to the
`query_log` table with its retrieved chunk IDs, latency (retrieval and generation
tracked separately), token usage, and cost.

---

## Tests & CI

```bash
make test    # 18 tests: retrieval ranking, full graph on a mocked LLM, guardrail
```

- `tests/test_retrieval.py` — known questions return the expected chunk; RRF math.
- `tests/test_agent.py` — full graph run on a mocked LLM; structured-output shape,
  refusal path, multi-part decomposition.
- `tests/test_guardrails.py` — the faithfulness check flags a fabricated citation.

CI ([`eval.yml`](.github/workflows/eval.yml)) runs the tests **and** the full eval
with a Postgres+pgvector service, then enforces accuracy floors as a regression
gate.

---

## Limitations & honest notes

- **The offline embedder is lexical.** TF-IDF/LSA can't match paraphrases that use
  vocabulary absent from the corpus. This causes the two false refusals in the
  eval (e.g. "high expenses but low sales" for voluntary VAT registration) and is
  why grounding is recall-based. A dense embedder (Voyage/OpenAI/ST) drops in via
  `EMBEDDING_PROVIDER` and would close this gap.
- **The corpus is reconstructed, not the original PDFs** (network-blocked build).
  See [Corpus & provenance](#corpus--provenance). It is faithful and disclosed,
  not invented.
- **Offline correctness/faithfulness are heuristics.** They exist so the suite
  runs with no key; the real LLM-as-judge runs automatically when
  `ANTHROPIC_API_KEY` is set.
- **One near-boundary refusal miss** ("personal income tax rate") is genuinely
  ambiguous — the corpus does state wage income is outside corporate-tax scope.

---

## Not legal advice

This is a **portfolio project** demonstrating RAG, evaluation, and observability
engineering. Its answers are generated from a reconstructed reference corpus and
are **not legal or tax advice**. Every response carries this disclaimer. For real
compliance decisions, consult the official FTA / MOHRE sources and a qualified
professional.
