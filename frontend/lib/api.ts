import type { AdminResponse, AnswerResponse } from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export async function ask(question: string): Promise<AnswerResponse> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Request failed (${res.status}): ${detail}`);
  }
  return (await res.json()) as AnswerResponse;
}

export async function fetchAdmin(): Promise<AdminResponse> {
  const res = await fetch(`${API_BASE}/admin/stats`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Stats failed (${res.status})`);
  return (await res.json()) as AdminResponse;
}
