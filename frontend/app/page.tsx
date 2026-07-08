"use client";

import { useEffect, useRef, useState } from "react";
import { ask } from "@/lib/api";
import type { AnswerResponse, Confidence } from "@/lib/types";

const SAMPLES = [
  "Does a UAE business need to register for corporate tax if annual revenue is under 3 million AED?",
  "How many days of annual leave after one year of service?",
  "Do I need to register for VAT and corporate tax?",
  "What is the minimum wage in Dubai?",
];

const CONFIDENCE_STYLE: Record<Confidence, string> = {
  high: "bg-emerald-100 text-emerald-800 border-emerald-200",
  medium: "bg-amber-100 text-amber-800 border-amber-200",
  low: "bg-rose-100 text-rose-800 border-rose-200",
};

interface Turn {
  question: string;
  response?: AnswerResponse;
  error?: string;
  loading: boolean;
}

export default function ChatPage() {
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const autoAsked = useRef(false);

  // Support a shareable ?q= link that auto-submits on load.
  useEffect(() => {
    if (autoAsked.current) return;
    autoAsked.current = true;
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) void submit(q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function submit(question: string) {
    const q = question.trim();
    if (!q) return;
    setInput("");
    const index = turns.length;
    setTurns((t) => [...t, { question: q, loading: true }]);
    try {
      const response = await ask(q);
      setTurns((t) =>
        t.map((turn, i) => (i === index ? { ...turn, response, loading: false } : turn)),
      );
    } catch (err) {
      setTurns((t) =>
        t.map((turn, i) =>
          i === index
            ? { ...turn, error: (err as Error).message, loading: false }
            : turn,
        ),
      );
    }
  }

  return (
    <div className="space-y-6">
      <section>
        <h1 className="text-xl font-semibold">Ask a UAE SME compliance question</h1>
        <p className="mt-1 text-sm text-subtle">
          VAT, corporate tax, and labour law — answered from official FTA / MOHRE
          source documents, with citations to the exact article and page.
        </p>
      </section>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submit(input);
        }}
        className="flex gap-2"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. What is the VAT registration threshold?"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-slate-500"
        />
        <button
          type="submit"
          className="rounded-lg bg-ink px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"
        >
          Ask
        </button>
      </form>

      {turns.length === 0 && (
        <div className="flex flex-wrap gap-2">
          {SAMPLES.map((s) => (
            <button
              key={s}
              onClick={() => void submit(s)}
              className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-subtle hover:border-slate-400 hover:text-ink"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      <div className="space-y-5">
        {turns.map((turn, i) => (
          <TurnView key={i} turn={turn} />
        ))}
      </div>
    </div>
  );
}

function TurnView({ turn }: { turn: Turn }) {
  return (
    <div className="space-y-2">
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-ink px-4 py-2 text-sm text-white">
          {turn.question}
        </div>
      </div>
      {turn.loading && <div className="text-sm text-subtle">Retrieving and reasoning…</div>}
      {turn.error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {turn.error}
        </div>
      )}
      {turn.response && <AnswerView response={turn.response} />}
    </div>
  );
}

function AnswerView({ response }: { response: AnswerResponse }) {
  const notCovered = !response.covered_by_corpus;
  return (
    <div
      className={`rounded-2xl rounded-bl-sm border px-4 py-3 text-sm ${
        notCovered ? "border-amber-300 bg-amber-50" : "border-slate-200 bg-white"
      }`}
    >
      <div className="mb-2 flex flex-wrap items-center gap-2">
        {notCovered ? (
          <span className="rounded-full border border-amber-300 bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800">
            Not covered by this corpus
          </span>
        ) : (
          <span
            className={`rounded-full border px-2 py-0.5 text-xs font-medium ${CONFIDENCE_STYLE[response.confidence]}`}
          >
            {response.confidence} confidence
          </span>
        )}
        {response.guardrail && !notCovered && (
          <span
            className={`rounded-full border px-2 py-0.5 text-xs ${
              response.guardrail.passed
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-rose-200 bg-rose-50 text-rose-700"
            }`}
            title={response.guardrail.notes}
          >
            {response.guardrail.passed ? "✓ citations verified" : "⚠ faithfulness flagged"}
          </span>
        )}
        {response.sub_questions.length > 1 && (
          <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs text-subtle">
            {response.sub_questions.length}-part question
          </span>
        )}
      </div>

      <div className="whitespace-pre-wrap leading-relaxed">{response.answer}</div>

      {response.citations.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {response.citations.map((c, i) => (
            <span
              key={i}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs text-slate-700"
              title={`${c.document} · ${c.section} · page ${c.page}`}
            >
              <span className="font-medium">{c.document}</span>
              <span className="text-subtle">·</span>
              <span>{c.section}</span>
              <span className="text-subtle">· p{c.page}</span>
            </span>
          ))}
        </div>
      )}

      {response.retrieved_chunks.length > 0 && (
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-subtle hover:text-ink">
            Show retrieved source passages ({response.retrieved_chunks.length})
          </summary>
          <div className="mt-2 space-y-2">
            {response.retrieved_chunks.map((sc) => (
              <div key={sc.chunk.id} className="rounded-md border border-slate-100 bg-slate-50 p-2">
                <div className="mb-1 font-medium text-slate-700">
                  {sc.chunk.source_document} · {sc.chunk.section_or_article} · page{" "}
                  {sc.chunk.page_number}
                  <span className="ml-2 font-normal text-subtle">
                    rerank {sc.rerank_score.toFixed(2)}
                  </span>
                </div>
                <div className="text-slate-600">{sc.chunk.content}</div>
              </div>
            ))}
          </div>
        </details>
      )}

      <div className="mt-3 border-t border-slate-100 pt-2 text-[11px] text-subtle">
        {response.model} · retrieval {response.retrieval_ms.toFixed(0)}ms · generation{" "}
        {response.generation_ms.toFixed(0)}ms · ${response.cost_usd.toFixed(6)} · req{" "}
        {response.request_id}
      </div>
      <div className="mt-2 text-[11px] italic text-subtle">{response.disclaimer}</div>
    </div>
  );
}
