import type {
  Brief,
  EvalReport,
  ExperimentDetail,
  ExperimentListItem,
  ExperimentRecord,
  Health,
  IngestReport,
  DirectionStatus,
  LibraryDoc,
  PlanSummary,
  ResearchPlan,
  Run,
  RunDetail,
  RunSummary,
  Step,
  StreamHandlers,
} from "./types";
export const USE_FIXTURES = process.env.NEXT_PUBLIC_USE_FIXTURES === "1";
export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** Pause before the next replayed step: real gap scaled down, within sane bounds. */
export function replayGapMs(cur: Step, next: Step | undefined): number {
  if (!next) return 0;
  return Math.min(2000, Math.max(200, (next.started_at - cur.started_at) * 250));
}
const MAX_RECONNECTS = 2;

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Fixtures are loaded lazily so live builds never fetch them.
const fx = {
  health: async () => (await import("../fixtures/health")).default,
  runs: async () => (await import("../fixtures/runs")).default,
  details: async () => (await import("../fixtures/runs")).details,
  library: async () => (await import("../fixtures/library")).default,
  eval: async () => (await import("../fixtures/eval-latest")).default,
  plan: async () => await import("../fixtures/plan"),
  experiment: async () => await import("../fixtures/experiment"),
};

// Fixture plans live in memory so approve/reject works in demo mode.
let fixturePlan: ResearchPlan | null = null;
async function fixturePlanState(): Promise<ResearchPlan> {
  fixturePlan ??= structuredClone((await fx.plan()).plan) as ResearchPlan;
  return fixturePlan;
}

export async function getHealth(): Promise<Health> {
  if (USE_FIXTURES) return fx.health();
  return request<Health>("/api/health");
}

export async function listRuns(): Promise<RunSummary[]> {
  if (USE_FIXTURES) return fx.runs();
  return request<RunSummary[]>("/api/runs");
}

export async function getRun(runId: string): Promise<RunDetail> {
  if (USE_FIXTURES) {
    const found = (await fx.details()).find((d) => d.run.run_id === runId);
    if (found) return found;
    const exp = (await fx.experiment()).experimentRuns.find((r) => r.run.run_id === runId);
    if (!exp) throw new ApiError(404, "run not found");
    return { run: exp.run, brief: null, running: false };
  }
  return request<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
}

export type ExportFormat = "md" | "bib" | "json" | "html";

export function exportUrl(runId: string, format: ExportFormat): string {
  return `${API_URL}/api/runs/${encodeURIComponent(runId)}/export?format=${format}`;
}

export async function ask(
  question: string,
  arxivEnabled: boolean,
): Promise<{ run_id: string }> {
  if (USE_FIXTURES) {
    await sleep(150);
    const all = await fx.details();
    // The BERT question has its own recorded run (it uses the Scout); anything else replays the library-only run.
    return { run_id: (/bert/i.test(question) ? all[0] : all[1]).run.run_id };
  }
  return request<{ run_id: string }>("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, arxiv_enabled: arxivEnabled }),
  });
}

export async function planGoal(
  goal: string,
  arxivEnabled: boolean,
  sourceRunIds: string[] = [],
): Promise<{ run_id: string; plan_id: string }> {
  if (USE_FIXTURES) {
    await sleep(150);
    const { planRun } = await fx.plan();
    return { run_id: planRun.run_id, plan_id: planRun.plan_id };
  }
  return request<{ run_id: string; plan_id: string }>("/api/plans", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ goal, arxiv_enabled: arxivEnabled, source_run_ids: sourceRunIds }),
  });
}

export async function listPlans(): Promise<PlanSummary[]> {
  if (USE_FIXTURES) {
    const p = await fixturePlanState();
    return [
      {
        plan_id: p.plan_id,
        goal: p.goal,
        created_at: p.created_at,
        n_directions: p.directions.length,
        approved: p.directions.filter((d) => d.status === "approved").length,
        rejected: p.directions.filter((d) => d.status === "rejected").length,
      },
    ];
  }
  return request<PlanSummary[]>("/api/plans");
}

export async function getPlan(planId: string): Promise<ResearchPlan> {
  if (USE_FIXTURES) {
    const p = await fixturePlanState();
    if (p.plan_id !== planId) throw new ApiError(404, "plan not found");
    return structuredClone(p);
  }
  return request<ResearchPlan>(`/api/plans/${encodeURIComponent(planId)}`);
}

export async function setDirectionStatus(
  planId: string,
  directionId: string,
  status: DirectionStatus,
  note?: string,
): Promise<ResearchPlan> {
  // `note` is sent only when the user changed it; null clears it.
  if (USE_FIXTURES) {
    await sleep(200);
    const p = await fixturePlanState();
    const d = p.directions.find((x) => x.id === directionId);
    if (!d) throw new ApiError(404, "direction not found");
    d.status = status;
    if (note !== undefined) d.note = note || null;
    return structuredClone(p);
  }
  return request<ResearchPlan>(
    `/api/plans/${encodeURIComponent(planId)}/directions/${encodeURIComponent(directionId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(note === undefined ? { status } : { status, note: note || null }),
    },
  );
}

/** Recorded steps of the run that produced a plan; empty when they are not available. */
export async function getPlanSteps(plan: ResearchPlan): Promise<Step[]> {
  if (USE_FIXTURES) {
    const { planRun } = await fx.plan();
    return plan.run_id === planRun.run_id ? planRun.steps : [];
  }
  try {
    return (await getRun(plan.run_id)).run.steps;
  } catch {
    return [];
  }
}

/** The run that produced a plan (config and totals); null when it is not available. */
export async function getPlanRun(plan: ResearchPlan): Promise<Run | null> {
  if (USE_FIXTURES) return null;
  try {
    return (await getRun(plan.run_id)).run;
  } catch {
    return null;
  }
}

export type PlanExportFormat = "md" | "html";

export function planExportUrl(planId: string, format: PlanExportFormat): string {
  return `${API_URL}/api/plans/${encodeURIComponent(planId)}/export?format=${format}`;
}

export async function listExperiments(): Promise<ExperimentListItem[]> {
  if (USE_FIXTURES) return (await fx.experiment()).experimentList;
  return request<ExperimentListItem[]>("/api/experiments");
}

export async function getExperiment(experimentId: string): Promise<ExperimentDetail> {
  if (USE_FIXTURES) {
    const found = (await fx.experiment()).experiments.find((e) => e.experiment_id === experimentId);
    if (!found) throw new ApiError(404, "experiment not found");
    return structuredClone(found);
  }
  return request<ExperimentDetail>(`/api/experiments/${encodeURIComponent(experimentId)}`);
}

export async function runExperiment(
  planId: string,
  directionId: string,
  backend?: "fabricpc" | "torch",
): Promise<{ run_id: string; experiment_id: string }> {
  if (USE_FIXTURES) {
    await sleep(150);
    const { supportedExperiment } = await fx.experiment();
    return { run_id: supportedExperiment.run_id, experiment_id: supportedExperiment.experiment_id };
  }
  return request<{ run_id: string; experiment_id: string }>(
    `/api/plans/${encodeURIComponent(planId)}/directions/${encodeURIComponent(directionId)}/experiment`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(backend ? { backend } : {}),
    },
  );
}

export async function getLibrary(): Promise<{ docs: LibraryDoc[] }> {
  if (USE_FIXTURES) return fx.library();
  return request<{ docs: LibraryDoc[] }>("/api/library");
}

export async function uploadFiles(files: File[]): Promise<IngestReport> {
  if (USE_FIXTURES) {
    await sleep(500);
    return {
      added: files.filter((f) => /\.(pdf|txt|md|docx)$/i.test(f.name)).map((f) => f.name),
      skipped: files
        .filter((f) => !/\.(pdf|txt|md|docx)$/i.test(f.name))
        .map((f): [string, string] => [f.name, "unsupported file type"]),
    };
  }
  const form = new FormData();
  for (const f of files) form.append("files", f);
  return request<IngestReport>("/api/library/upload", {
    method: "POST",
    body: form,
  });
}

export async function ingestArxiv(ids: string[]): Promise<IngestReport> {
  if (USE_FIXTURES) {
    await sleep(500);
    return {
      added: ids.slice(0, 1),
      skipped: ids.slice(1).map((i): [string, string] => [i, "already in library"]),
    };
  }
  return request<IngestReport>("/api/library/arxiv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ids }),
  });
}

export async function getEvalLatest(): Promise<EvalReport> {
  if (USE_FIXTURES) return fx.eval();
  return request<EvalReport>("/api/eval/latest");
}

/** Subscribe to a run's events. Returns an unsubscribe function. */
export function subscribeRun(runId: string, h: StreamHandlers): () => void {
  if (USE_FIXTURES) return mockStream(runId, h);

  const es = new EventSource(
    `${API_URL}/api/runs/${encodeURIComponent(runId)}/events`,
  );
  let finished = false;
  let retries = 0;
  const finish = () => {
    finished = true;
    es.close();
  };
  const parse = (e: MessageEvent) => {
    try {
      return JSON.parse(e.data);
    } catch {
      return null;
    }
  };

  es.addEventListener("step", (e) => {
    const step = parse(e as MessageEvent) as Step | null;
    if (step) h.onStep?.(step);
  });
  es.addEventListener("brief", (e) => {
    const brief = parse(e as MessageEvent) as Brief | null;
    if (brief) h.onBrief?.(brief);
  });
  es.addEventListener("plan", (e) => {
    const plan = parse(e as MessageEvent) as ResearchPlan | null;
    if (plan) h.onPlan?.(plan);
  });
  es.addEventListener("experiment", (e) => {
    const record = parse(e as MessageEvent) as ExperimentRecord | null;
    if (record) h.onExperiment?.(record);
  });
  es.addEventListener("done", () => {
    finish();
    h.onDone?.();
  });
  // Named "error" events carry data; transport errors do not.
  es.addEventListener("error", (e) => {
    const me = e as MessageEvent;
    if (typeof me.data === "string" && me.data) {
      const body = parse(me) as { message?: string } | null;
      finish();
      h.onError?.(body?.message ?? "run failed");
      return;
    }
    // The server replays from step 0 and the hook dedupes by idx, so a short
    // blip can be ridden out by letting EventSource reconnect.
    if (!finished) {
      if (es.readyState === EventSource.CONNECTING && retries < MAX_RECONNECTS) {
        retries += 1;
        return;
      }
      finish();
      h.onError?.("Connection to the run stream was lost");
    }
  });

  return () => {
    finished = true;
    es.close();
  };
}

/** Replay a recorded run, with gaps scaled down from the real timings. */
function mockStream(runId: string, h: StreamHandlers): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const play = (steps: Step[], finish: () => void) => {
    let i = 0;
    const tick = () => {
      if (stopped) return;
      if (i < steps.length) {
        const s = steps[i++];
        h.onStep?.(s);
        timer = setTimeout(tick, replayGapMs(s, steps[i]));
        return;
      }
      finish();
      h.onDone?.();
    };
    timer = setTimeout(tick, 400);
  };
  const replayRecorded = async () => {
    const { planRun } = await fx.plan();
    if (stopped) return;
    if (runId === planRun.run_id) {
      const plan = await fixturePlanState();
      play(planRun.steps, () => h.onPlan?.(structuredClone(plan)));
      return;
    }
    const all = await fx.details();
    if (stopped) return;
    const { run, brief } = all.find((d) => d.run.run_id === runId) ?? all[0];
    play(run.steps, () => brief && h.onBrief?.(brief));
  };
  void fx.experiment().then(({ experimentRuns }) => {
    if (stopped) return;
    const rec = experimentRuns.find((r) => r.run.run_id === runId);
    if (rec) play(rec.run.steps, () => h.onExperiment?.(structuredClone(rec.record)));
    else void replayRecorded();
  });
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}
