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
export interface ExperimentTask {
  task: "spec" | "write_regions" | "fix" | "judge";
  direction?: string;
  problems?: string[];
}
// Experimenter and Results Critic handoffs: the output is the spec, region line counts or the
// judgement, depending on the task.
export type ExperimentHandoffStep = StepBase & {
  kind: "handoff";
  input: ExperimentTask;
  output: Record<string, unknown>;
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
/** The last step of an experiment run carries the finished record. */
export type ExperimentFinalStep = StepBase & { kind: "final"; input: string; output: ExperimentRecord };
/** The last step of a plan run carries the whole plan. */
export type PlanFinalStep = StepBase & { kind: "final"; input: string; output: ResearchPlan };
export type ErrorStep = StepBase & {
  kind: "error";
  input: unknown;
  output: { error: string; span_kind: StepKind };
};

export type Step =
  | PlanStep
  | HandoffStep
  | ExperimentHandoffStep
  | LlmStep
  | ToolStep
  | CritiqueStep
  | FinalStep
  | PlanFinalStep
  | ExperimentFinalStep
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
  kind?: "ask" | "plan" | "experiment";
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
  active_kind?: "ask" | "plan" | "experiment" | null;
  active_plan_id?: string | null;
  active_experiment_id?: string | null;
  /** False when the experiment environment (experiments/.venv, MNIST) is not set up. */
  experiments_ready?: boolean;
}

export interface DocMeta {
  doc_id: string;
  title: string;
  origin: "file" | "arxiv" | "experiment";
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
  onPlan?: (plan: ResearchPlan) => void;
  onExperiment?: (record: ExperimentRecord) => void;
  onError?: (message: string) => void;
  onDone?: () => void;
}

export type NoveltyVerdict = "novel" | "incremental" | "done_before";
export type NoveltyScope = "library" | "library+arxiv";
export type DirectionStatus = "draft" | "approved" | "rejected";

export interface PriorWork {
  doc_id: string;
  title: string;
  eids: string[];
  how_it_differs: string;
}

export interface Novelty {
  verdict: NoveltyVerdict;
  reason: string;
  eids: string[];
  scope: NoveltyScope;
  /** False when no check completed; absent in plans saved before the field existed. */
  verified?: boolean;
}

export type ExperimentVerdict = "supported" | "refuted" | "inconclusive";
export type DirectionExperimentVerdict = ExperimentVerdict | "invalid" | "failed";
export type ExperimentStatus =
  | "queued"
  | "writing"
  | "smoke"
  | "fixing"
  | "running"
  | "judging"
  | "done"
  | "failed"
  | "invalid";

export interface Condition {
  name: string;
  params: Record<string, number | string | boolean>;
  is_baseline: boolean;
}

export interface ExperimentSpec {
  backend: "fabricpc" | "torch";
  benchmark: "split_mnist" | "permuted_mnist";
  n_tasks: number;
  epochs_per_task: number;
  batch_size: number;
  conditions: Condition[];
  primary_metric: "acc" | "bwt" | "forgetting";
  expected_direction: "higher" | "lower";
  rationale: string;
}

export interface RunResultOut {
  condition: string;
  seed: number;
  acc_matrix: (number | null)[][];
  acc: number | null;
  bwt: number | null;
  forgetting: number | null;
  params: number | null;
  seconds: number | null;
  task1_acc_after_task1: number | null;
  check_failures: string[];
}

export interface ConditionSummary {
  name: string;
  mean: number;
  std: number;
  n: number;
  diff_vs_baseline: number | null;
  clear: boolean | null;
  acc_mean?: number | null;
  learning_acc_mean?: number | null;
  note?: string | null;
}

export interface ExperimentRecord {
  experiment_id: string;
  plan_id: string;
  direction_id: string;
  spec: ExperimentSpec;
  code_hash: string;
  lock_hash: string;
  status: ExperimentStatus;
  reason: string | null;
  fix_attempts: number;
  results: RunResultOut[];
  summary: ConditionSummary[];
  verdict: ExperimentVerdict | null;
  verdict_text: string | null;
  code_matches_hypothesis: boolean | null;
  run_id: string;
  created_at: string;
  updated_at: string;
}

/** The two regions the Experimenter writes; the rest of the learner file is fixed harness code. */
export type CodeRegion = "model" | "train_task";

/** GET /api/experiments/{id}: the record plus the generated code and the end of the sandbox log. */
export interface ExperimentDetail extends ExperimentRecord {
  code?: Partial<Record<CodeRegion, string>> | null;
  log_tail?: string | null;
}

export interface ExperimentListItem {
  experiment_id: string;
  plan_id: string;
  direction_id: string;
  status: ExperimentStatus;
  verdict: ExperimentVerdict | null;
  created_at: string;
}

export interface Direction {
  id: string;
  title: string;
  summary: string;
  hypothesis: string;
  falsifying_experiment: string;
  smallest_experiment: string;
  baselines: string[];
  metrics: string[];
  ablations: string[];
  confounds: string[];
  eids: string[];
  novelty: Novelty | null;
  prior_work: PriorWork[];
  status: DirectionStatus;
  note: string | null;
  experiment_id?: string | null;
  experiment_verdict?: DirectionExperimentVerdict | null;
}

export interface ResearchPlan {
  plan_id: string;
  goal: string;
  source_run_ids: string[];
  directions: Direction[];
  run_id: string;
  created_at: string;
  updated_at: string;
  degraded_reason: string | null;
  evidence: Evidence[];
}

export interface PlanSummary {
  plan_id: string;
  goal: string;
  created_at: string;
  n_directions: number;
  approved: number;
  rejected: number;
}
