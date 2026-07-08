export type Confidence = "high" | "medium" | "low";

export interface Citation {
  document: string;
  section: string;
  page: number;
}

export interface Chunk {
  id: number;
  source_document: string;
  section_or_article: string;
  page_number: number;
  chunk_index: number;
  content: string;
}

export interface ScoredChunk {
  chunk: Chunk;
  vector_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number;
}

export interface GuardrailReport {
  passed: boolean;
  verified_citations: Citation[];
  hallucinated_citations: Citation[];
  unsupported_claim_ratio: number;
  notes: string;
}

export interface AnswerResponse {
  question: string;
  answer: string;
  citations: Citation[];
  confidence: Confidence;
  grounded: boolean;
  covered_by_corpus: boolean;
  disclaimer: string;
  guardrail: GuardrailReport | null;
  sub_questions: string[];
  retrieved_chunks: ScoredChunk[];
  request_id: string;
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  model: string;
}

export interface AdminStats {
  total_queries: number;
  avg_latency_ms: number;
  avg_cost_usd: number;
  total_cost_usd: number;
  avg_retrieval_ms: number;
  avg_generation_ms: number;
  low_confidence_rate: number;
  refusal_rate: number;
}

export interface RecentQuery {
  request_id: string;
  created_at: string;
  question: string;
  confidence: Confidence;
  grounded: boolean;
  covered_by_corpus: boolean;
  citations: Citation[];
  total_ms: number;
  cost_usd: number;
  model: string;
}

export interface TimeseriesPoint {
  created_at: string;
  total_ms: number;
  cost_usd: number;
  low_confidence: boolean;
}

export interface AdminResponse {
  stats: AdminStats;
  recent: RecentQuery[];
  timeseries: TimeseriesPoint[];
}
