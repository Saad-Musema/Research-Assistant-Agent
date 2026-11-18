export type AgentName =
  | "supervisor"
  | "librarian"
  | "scout"
  | "analyst"
  | "writer"
  | "critic";

export const AGENTS: AgentName[] = [
  "supervisor",
  "librarian",
  "scout",
  "analyst",
  "writer",
  "critic",
];

export type StepKind =
  | "plan"
  | "handoff"
  | "llm"
  | "tool"
  | "critique"
  | "final"
  | "error";

export interface Usage {
  input_tokens: number;
  output_tokens: number;
}

export interface Step {
  idx: number;
  kind: StepKind;
  agent: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  input: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  output: any;
  started_at: number;
  latency_ms: number;
  usage: Usage | null;
}

export interface RunTotals {
  llm_calls: number;
  cached_calls: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
}

export interface Run {
  run_id: string;
  question: string;
  created_at: string;
  config: Record<string, unknown>;
  steps: Step[];
  totals: RunTotals;
}

export type EvidenceSource = "library" | "arxiv";

export interface Evidence {
  eid: string;
  chunk_id: string;
  doc_id: string;
  title: string;
  page: number | null;
  text: string;
  source: EvidenceSource;
}

export interface ComparisonRow {
  paper: string;
  method: string;
  data: string;
  result: string;
  eids: string[];
}

export type BriefStatus = "supported" | "partial" | "refused";

export interface Brief {
  run_id: string;
  question: string;
  answer_markdown: string;
  status: BriefStatus;
  citations: Evidence[];
  comparison: ComparisonRow[];
  gaps: string[];
  unsupported_claims: string[];
}

export interface RunSummary {
  run_id: string;
  question: string;
  created_at: string;
  status: BriefStatus | null;
  totals: RunTotals;
}

export interface RunDetail {
  run: Run;
  brief: Brief | null;
}

export interface Health {
  provider: string;
  model: string;
  docs: number;
  chunks: number;
  replay: boolean;
}

export interface DocMeta {
  doc_id: string;
  title: string;
  origin: "file" | "arxiv";
  path: string | null;
  authors: string[];
  year: number | null;
}

export interface LibraryDoc extends DocMeta {
  n_chunks: number;
}

export interface IngestReport {
  added: string[];
  skipped: [string, string][];
}

export interface MetricStat {
  mean: number;
  std: number;
  n: number;
}

export interface ItemResult {
  item_id: string;
  repeat: number;
  status: string;
  doc_recall: number | null;
  citation_validity: number | null;
  citation_precision: number | null;
  refusal_correct: number | null;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  run_id: string | null;
  error: string | null;
}

export interface EvalSummary {
  [metric: string]: MetricStat | number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  errors: number;
}

export interface EvalReport {
  config: Record<string, unknown>;
  repeats: number;
  n_items: number;
  per_item: ItemResult[];
  summary: EvalSummary;
}

export interface StreamHandlers {
  onStep?: (step: Step) => void;
  onBrief?: (brief: Brief) => void;
  onError?: (message: string) => void;
  onDone?: () => void;
}
