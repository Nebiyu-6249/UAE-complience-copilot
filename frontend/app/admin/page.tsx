"use client";

import { useEffect, useState } from "react";
import { fetchAdmin } from "@/lib/api";
import type { AdminResponse, TimeseriesPoint } from "@/lib/types";

export default function AdminPage() {
  const [data, setData] = useState<AdminResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchAdmin().then(setData).catch((e) => setError((e as Error).message));
  }, []);

  if (error) {
    return (
      <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
        Could not load stats: {error}
      </div>
    );
  }
  if (!data) return <div className="text-sm text-subtle">Loading dashboard…</div>;

  const { stats, recent, timeseries } = data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">Admin dashboard</h1>
        <p className="mt-1 text-sm text-subtle">
          Usage, latency, cost, and where the system is struggling.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Total queries" value={stats.total_queries.toString()} />
        <Stat label="Avg latency" value={`${stats.avg_latency_ms.toFixed(0)} ms`} />
        <Stat label="Avg cost / query" value={`$${stats.avg_cost_usd.toFixed(6)}`} />
        <Stat
          label="Low-confidence rate"
          value={`${(stats.low_confidence_rate * 100).toFixed(0)}%`}
          alert={stats.low_confidence_rate > 0.25}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <Panel title="Latency per query (ms)">
          <Sparkline points={timeseries} accessor={(p) => p.total_ms} stroke="#2563eb" />
        </Panel>
        <Panel title="Low-confidence answers over time">
          <Sparkline
            points={timeseries}
            accessor={(p) => (p.low_confidence ? 1 : 0)}
            stroke="#e11d48"
            area
          />
        </Panel>
      </div>

      <Panel title={`Recent queries (${recent.length})`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-subtle">
              <tr className="border-b border-slate-200">
                <th className="py-2 pr-3">Question</th>
                <th className="py-2 pr-3">Confidence</th>
                <th className="py-2 pr-3">Covered</th>
                <th className="py-2 pr-3">Citations</th>
                <th className="py-2 pr-3">Latency</th>
                <th className="py-2 pr-3">Cost</th>
              </tr>
            </thead>
            <tbody>
              {recent.map((r) => (
                <tr key={r.request_id} className="border-b border-slate-100 align-top">
                  <td className="max-w-xs py-2 pr-3">{r.question}</td>
                  <td className="py-2 pr-3">
                    <ConfidencePill value={r.confidence} covered={r.covered_by_corpus} />
                  </td>
                  <td className="py-2 pr-3">{r.covered_by_corpus ? "yes" : "no"}</td>
                  <td className="py-2 pr-3 text-subtle">
                    {r.citations.map((c) => c.section.split("—")[0].trim()).join(", ") || "—"}
                  </td>
                  <td className="py-2 pr-3">{r.total_ms.toFixed(0)} ms</td>
                  <td className="py-2 pr-3">${r.cost_usd.toFixed(6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

function Stat({ label, value, alert }: { label: string; value: string; alert?: boolean }) {
  return (
    <div
      className={`rounded-xl border bg-white p-3 ${
        alert ? "border-rose-200" : "border-slate-200"
      }`}
    >
      <div className="text-xs text-subtle">{label}</div>
      <div className={`mt-1 text-xl font-semibold ${alert ? "text-rose-600" : ""}`}>
        {value}
      </div>
    </div>
  );
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="mb-3 text-sm font-medium">{title}</div>
      {children}
    </div>
  );
}

function ConfidencePill({ value, covered }: { value: string; covered: boolean }) {
  if (!covered)
    return (
      <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 text-amber-700">
        refused
      </span>
    );
  const cls =
    value === "high"
      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
      : value === "medium"
        ? "border-amber-200 bg-amber-50 text-amber-700"
        : "border-rose-200 bg-rose-50 text-rose-700";
  return <span className={`rounded-full border px-2 py-0.5 ${cls}`}>{value}</span>;
}

function Sparkline({
  points,
  accessor,
  stroke,
  area,
}: {
  points: TimeseriesPoint[];
  accessor: (p: TimeseriesPoint) => number;
  stroke: string;
  area?: boolean;
}) {
  const w = 320;
  const h = 80;
  if (points.length < 2) return <div className="text-xs text-subtle">Not enough data yet.</div>;
  const values = points.map(accessor);
  const max = Math.max(...values, 1);
  const step = w / (points.length - 1);
  const coords = values.map((v, i) => [i * step, h - (v / max) * (h - 8) - 4] as const);
  const line = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const fill = `${line} L${w},${h} L0,${h} Z`;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full" preserveAspectRatio="none">
      {area && <path d={fill} fill={stroke} opacity={0.12} />}
      <path d={line} fill="none" stroke={stroke} strokeWidth={1.5} />
    </svg>
  );
}
