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

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface Message {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls: ToolCall[];
  tool_call_id: string | null;
}

export interface LLMResponse {
  text: string;
  tool_calls: ToolCall[];
  usage: Usage;
  model: string;
  cached: boolean;
}

export type Route = "library" | "arxiv" | "both";

export interface SubQuestion {
  id: string;
  text: string;
  route: Route;
}

export interface Plan {
  sub_questions: SubQuestion[];
  needs_comparison: boolean;
  // set when the planner failed and the supervisor fell back to one sub-question
  fallback?: string;
}

export interface AgentTask {
  task_id: string;
  agent: "librarian" | "scout" | "analyst" | "writer" | "critic";
  instruction: string;
  sub_question_id: string | null;
}

export interface AgentResult {
  task_id: string;
  agent: string;
  summary: string;
  evidence_ids: string[];
  ok: boolean;
  error: string | null;
}

export interface Claim {
  text: string;
  eids: string[];
}

export interface Draft {
  answer_markdown: string;
  claims: Claim[];
  gaps: string[];
  refused: boolean;
}

export interface ClaimVerdict {
  claim: string;
  supported: boolean;
  reason: string;
  follow_up_query: string | null;
}

export interface Critique {
  verdicts: ClaimVerdict[];
  invalid_citations: string[];
  quote_mismatches: string[];
}

interface StepBase {
  idx: number;
  agent: string;
  started_at: number;
  latency_ms: number;
  usage: Usage | null;
}

export type PlanStep = StepBase & { kind: "plan"; input: string; output: Plan };
export type HandoffStep = StepBase & {
  kind: "handoff";
  input: AgentTask;
  output: AgentResult;
};
export type LlmStep = StepBase & {
  kind: "llm";
  input: Message[];
  output: LLMResponse;
};
export type ToolStep = StepBase & {
  kind: "tool";
  input: { name: string; arguments: Record<string, unknown> };
  output: string;
};
export type CritiqueStep = StepBase & {
  kind: "critique";
  input: Draft;
  output: Critique;
};
export type FinalStep = StepBase & { kind: "final"; input: string; output: Brief };
export type ErrorStep = StepBase & {
  kind: "error";
  input: unknown;
  output: { error: string; span_kind: StepKind };
};

export type Step =
  | PlanStep
  | HandoffStep
  | LlmStep
  | ToolStep
  | CritiqueStep
  | FinalStep
  | ErrorStep;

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
  // every E-id the final draft cited, before validity filtering
  cited_eids_raw: string[];
  // set when a stage degraded on an LLM error, e.g. "writer: LLMError"
  degraded_reason: string | null;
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
  // true while the run is in progress (run is built from buffered steps)
  running: boolean;
}

export interface Health {
  provider: string;
  model: string;
  docs: number;
  chunks: number;
  replay: boolean;
  active_run_id: string | null;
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
  llm_calls: number;
  cached_calls: number;
  degraded: string | null;
  run_id: string | null;
  error: string | null;
}

export interface EvalSummary {
  [metric: string]: MetricStat | number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  mean_input_tokens: number;
  mean_output_tokens: number;
  errors: number;
  degraded: number;
  cached_fraction: number;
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
