import type {
  AgentResult,
  AgentTask,
  Brief,
  Critique,
  Plan,
  ResearchPlan,
  Step,
} from "./types";

export type StageId =
  | "plan"
  | "gather"
  | "compare"
  | "write"
  | "check"
  | "done"
  | "propose"
  | "novelty";
export type StageState = "pending" | "active" | "done" | "skipped";

export interface Stage {
  id: StageId;
  label: string;
  state: StageState;
  /** Set on Gather when the critic sent the crew back for another pass. */
  round: number;
}

const STAGE_ORDER: StageId[] = ["plan", "gather", "compare", "write", "check", "done"];
const STAGE_LABEL: Record<StageId, string> = {
  plan: "Plan",
  gather: "Gather",
  compare: "Compare",
  write: "Write",
  check: "Check",
  done: "Done",
  propose: "Propose",
  novelty: "Novelty",
};

function stageOf(s: Step): StageId {
  switch (s.kind) {
    case "plan":
      return "plan";
    case "final":
      return "done";
    case "critique":
      return "check";
    case "error":
      return "check";
    default:
      break;
  }
  switch (s.agent) {
    case "planner":
    case "supervisor":
      return "plan";
    case "librarian":
    case "scout":
      return "gather";
    case "analyst":
      return "compare";
    case "writer":
      return "write";
    case "critic":
      return "check";
    default:
      return "gather";
  }
}

const PLAN_STAGE_ORDER: StageId[] = ["gather", "propose", "novelty", "done"];

function planStageOf(s: Step): StageId {
  if (s.kind === "final") return "done";
  if (s.agent === "strategist") return "propose";
  if (s.agent === "novelty") return "novelty";
  return "gather";
}

/** Stepper for plan runs: Gather, Propose, Novelty, Done. */
export function derivePlanStages(steps: Step[], live: boolean): RunProgress {
  const seen = new Set<StageId>();
  let last: StageId | null = null;
  for (const s of steps) {
    if (s.kind === "error") continue;
    last = planStageOf(s);
    seen.add(last);
  }
  const finished = seen.has("done");
  const current = finished ? null : live ? last : null;
  const lastRank = last ? PLAN_STAGE_ORDER.indexOf(last) : -1;
  const stages: Stage[] = PLAN_STAGE_ORDER.map((id, rank) => {
    let state: StageState = "pending";
    if (seen.has(id) || (finished && id !== "done")) state = "done";
    // A plan with no evidence goes straight to proposing nothing.
    if (!seen.has(id) && rank < lastRank) state = "skipped";
    if (current === id) state = "active";
    if (finished && id === "done") state = "done";
    return { id, label: STAGE_LABEL[id], state, round: 1 };
  });
  return { stages, current, rounds: 1 };
}

export interface RunProgress {
  stages: Stage[];
  current: StageId | null;
  rounds: number;
}

/** Derive the stepper state from the steps seen so far. */
export function deriveStages(steps: Step[], live: boolean): RunProgress {
  const seen = new Set<StageId>();
  let rounds = 1;
  let highest = -1;
  let last: StageId | null = null;
  for (const s of steps) {
    if (s.kind === "error") continue;
    const st = stageOf(s);
    const rank = STAGE_ORDER.indexOf(st);
    // A gather step after write/check means a correction round.
    if (st === "gather" && highest >= STAGE_ORDER.indexOf("write")) {
      rounds += 1;
      highest = STAGE_ORDER.indexOf("gather");
    }
    highest = Math.max(highest, rank);
    seen.add(st);
    last = st;
  }
  const finished = seen.has("done");
  const hasWriter = seen.has("write") || seen.has("check") || finished;
  const current = finished ? null : live ? last : null;

  const stages: Stage[] = STAGE_ORDER.map((id) => {
    let state: StageState = "pending";
    if (seen.has(id)) state = "done";
    if (id === "compare" && !seen.has("compare") && hasWriter) state = "skipped";
    if (current === id) state = "active";
    // Anything before the current stage has completed.
    if (state === "pending" && current && STAGE_ORDER.indexOf(id) < STAGE_ORDER.indexOf(current)) {
      state = id === "compare" ? "skipped" : "done";
    }
    return { id, label: STAGE_LABEL[id], state, round: id === "gather" ? rounds : 1 };
  });
  if (finished) stages[5].state = "done";
  return { stages, current, rounds };
}

export type TaskStatus = "running" | "done" | "stopped" | "error";
export type AgentKey =
  | "planner"
  | "librarian"
  | "scout"
  | "analyst"
  | "writer"
  | "critic"
  | "strategist"
  | "novelty";

export interface TaskView {
  key: string;
  agent: AgentKey;
  status: TaskStatus;
  instruction: string;
  summary: string | null;
  task: AgentTask | null;
  result: AgentResult | null;
  plan: Plan | null;
  /** LLM and tool steps that belong to this task, in order. */
  steps: Step[];
  searches: { tool: string; query: string }[];
  passagesRead: number;
  evidenceCount: number;
  modelCalls: number;
  tokens: number;
  elapsedMs: number;
  round: number;
  error: string | null;
}

const asAgent = (a: string): AgentKey =>
  (["librarian", "scout", "analyst", "writer", "critic", "strategist", "novelty"].includes(a)
    ? a
    : "planner") as AgentKey;

function toolQuery(args: Record<string, unknown>): string {
  for (const k of ["query", "q"]) if (typeof args[k] === "string") return args[k] as string;
  return "";
}

function wall(steps: Step[]): number {
  if (!steps.length) return 0;
  const start = Math.min(...steps.map((s) => s.started_at));
  const end = Math.max(...steps.map((s) => s.started_at + s.latency_ms / 1000));
  return (end - start) * 1000;
}

function humanSummary(s: string): string {
  return s
    .replace(/^(\d+) claims?, refused=False$/i, "Drafted the brief with $1 claims")
    .replace(/^(\d+) claims?, refused=True$/i, "Declined to answer")
    .replace(/^0 of (\d+) claims unsupported$/i, "All $1 claims supported")
    .replace(/^stopped: reached max_steps=(\d+)/i, "Stopped at the $1-step limit")
    .replace(/^stopped: tool step budget of (\d+) exhausted/i, "Stopped: the $1-call tool budget ran out");
}

function build(
  key: string,
  steps: Step[],
  closer: Step | null,
  round: number,
  fallbackAgent: AgentKey,
  finished = false,
): TaskView {
  const work = steps.filter((s) => s.kind === "llm" || s.kind === "tool");
  const handoff = closer && closer.kind === "handoff" ? closer : null;
  const planStep = closer && closer.kind === "plan" ? closer : null;
  const errStep = steps.find((s) => s.kind === "error");
  const agent: AgentKey = handoff
    ? asAgent(handoff.input.agent)
    : planStep
      ? "planner"
      : steps.length
        ? asAgent(steps[0].agent)
        : fallbackAgent;

  const searches: TaskView["searches"] = [];
  let passages = 0;
  let modelCalls = 0;
  let tokens = 0;
  for (const s of work) {
    if (s.kind === "tool") {
      if (s.input.name === "read_chunk") passages += 1;
      else {
        const q = toolQuery(s.input.arguments ?? {});
        if (q) searches.push({ tool: s.input.name, query: q });
      }
    }
    if (s.kind === "llm") modelCalls += 1;
    if (s.usage) tokens += s.usage.input_tokens + s.usage.output_tokens;
  }

  let status: TaskStatus = "running";
  let error: string | null = null;
  if (handoff) {
    const r = handoff.output;
    if (r.error) {
      status = "error";
      error = r.error;
    } else if (/^stopped/i.test(r.summary)) status = "stopped";
    else status = "done";
  } else if (planStep || finished) status = "done";
  if (errStep && errStep.kind === "error") {
    status = "error";
    error = errStep.output.error;
  }

  const all = closer ? [...steps, closer] : steps;
  // Before the handoff arrives, the sub-question is the first line of the first user prompt.
  let liveInstruction = "";
  const reuse = work.find((s) => s.kind === "tool" && s.input.name === "reuse_evidence");
  if (reuse) liveInstruction = "Reuse the evidence cited by the source brief";
  else if (!handoff && (agent === "librarian" || agent === "scout")) {
    const first = work.find((s) => s.kind === "llm");
    if (first && first.kind === "llm") {
      const u = first.input.find((m) => m.role === "user");
      liveInstruction = u ? u.content.split("\n")[0].trim() : "";
    }
  }
  return {
    key: all.length ? `t-${all[0].idx}` : key,
    agent,
    status,
    instruction: handoff
      ? handoff.input.instruction.replace(/\s*Gather evidence; cite E-ids\.?\s*$/, "")
      : planStep
        ? "Break the question into sub-questions and route each one"
        : agent === "strategist"
          ? "Propose falsifiable research directions from the evidence"
          : agent === "novelty"
            ? "Check each direction against the closest prior work"
            : liveInstruction,
    summary: handoff ? humanSummary(handoff.output.summary) : null,
    task: handoff ? handoff.input : null,
    result: handoff ? handoff.output : null,
    plan: planStep ? planStep.output : null,
    steps: work,
    searches,
    passagesRead: passages,
    evidenceCount: handoff ? handoff.output.evidence_ids.length : 0,
    modelCalls,
    tokens,
    elapsedMs: wall(all),
    round,
    error,
  };
}

export interface RunView {
  tasks: TaskView[];
  critique: Critique | null;
  brief: Brief | null;
  /** Set on plan runs, whose final step carries the plan. */
  plan: ResearchPlan | null;
  hasError: string | null;
}

/** Group a flat step list into one view per agent task (a task ends at its handoff). */
export function groupTasks(steps: Step[]): RunView {
  const sorted = [...steps].sort((a, b) => a.idx - b.idx);
  const tasks: TaskView[] = [];
  let buf: Step[] = [];
  let critique: Critique | null = null;
  let brief: Brief | null = null;
  let plan: ResearchPlan | null = null;
  let hasError: string | null = null;
  let round = 1;
  let wroteOrChecked = false;

  for (const s of sorted) {
    if (s.kind === "critique") {
      critique = s.output;
      continue;
    }
    if (s.kind === "final") {
      if ("directions" in s.output) {
        plan = s.output;
        if (buf.length) tasks.push(build(`seg-${buf[0].idx}`, buf, null, round, "planner", true));
        buf = [];
      } else brief = s.output;
      continue;
    }
    if (s.kind === "plan") {
      tasks.push(build(`plan-${s.idx}`, buf, s, 1, "planner"));
      buf = [];
      continue;
    }
    if (s.kind === "handoff") {
      const a = s.input.agent;
      if ((a === "librarian" || a === "scout") && wroteOrChecked) {
        round += 1;
        wroteOrChecked = false;
      }
      if (a === "writer" || a === "critic") wroteOrChecked = true;
      tasks.push(build(`task-${s.idx}`, buf, s, round, asAgent(a)));
      buf = [];
      continue;
    }
    if (s.kind === "error") hasError = s.output.error;
    // Plan runs have no handoffs: a change of agent closes the previous task.
    if (buf.length && s.agent !== buf[0].agent && (s.agent === "strategist" || s.agent === "novelty")) {
      tasks.push(build(`seg-${buf[0].idx}`, buf, null, round, "planner", true));
      buf = [];
    }
    buf.push(s);
  }
  if (buf.length) tasks.push(build(`live-${buf[0].idx}`, buf, null, round, "planner"));
  if (plan) summarizePlanTasks(tasks, plan);
  return { tasks, critique, brief, plan, hasError };
}

function summarizePlanTasks(tasks: TaskView[], plan: ResearchPlan) {
  const n = plan.directions.length;
  const noun = (k: number) => `${k} direction${k === 1 ? "" : "s"}`;
  for (const t of tasks) {
    if (t.agent === "strategist") t.summary = `Proposed ${noun(n)}`;
    if (t.agent === "novelty") {
      const done = plan.directions.filter((d) => d.novelty?.verdict === "done_before").length;
      t.summary = `Checked ${noun(plan.directions.filter((d) => d.novelty).length)} against prior work, ${done} already done before`;
    }
  }
}

export interface RunMetrics {
  elapsedMs: number;
  llmCalls: number;
  tokens: number;
  cachedPct: number;
}

export function runMetrics(steps: Step[]): RunMetrics {
  let llm = 0;
  let cached = 0;
  let tokens = 0;
  for (const s of steps) {
    if (s.usage) tokens += s.usage.input_tokens + s.usage.output_tokens;
    if (s.kind === "llm") {
      llm += 1;
      if (s.output.cached) cached += 1;
    }
  }
  return {
    elapsedMs: wall(steps),
    llmCalls: llm,
    tokens,
    cachedPct: llm ? Math.round((cached / llm) * 100) : 0,
  };
}

export interface SourceGroup {
  docId: string;
  title: string;
  origin: "library" | "arxiv";
  pages: number[];
  eids: string[];
}

/** One entry per paper, not per chunk. */
export function groupSources(brief: Brief): SourceGroup[] {
  const map = new Map<string, SourceGroup>();
  for (const c of brief.citations) {
    let g = map.get(c.doc_id);
    if (!g) {
      g = { docId: c.doc_id, title: c.title, origin: c.source, pages: [], eids: [] };
      map.set(c.doc_id, g);
    }
    g.eids.push(c.eid);
    if (c.page != null && !g.pages.includes(c.page)) g.pages.push(c.page);
  }
  for (const g of map.values()) g.pages.sort((a, b) => a - b);
  return [...map.values()];
}

const ARXIV_ID = /^\d{4}\.\d{4,5}(v\d+)?$/;
export function arxivUrl(docId: string): string | null {
  return ARXIV_ID.test(docId) ? `https://arxiv.org/abs/${docId}` : null;
}
