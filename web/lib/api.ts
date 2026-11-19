import type {
  Brief,
  EvalReport,
  Health,
  IngestReport,
  LibraryDoc,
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
};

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
    if (!found) throw new ApiError(404, "run not found");
    return found;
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
  fx.details().then((all) => {
    if (stopped) return;
    const found = all.find((d) => d.run.run_id === runId) ?? all[0];
    const { run, brief } = found;
    let i = 0;
    const tick = () => {
      if (stopped) return;
      if (i < run.steps.length) {
        const s = run.steps[i++];
        h.onStep?.(s);
        timer = setTimeout(tick, replayGapMs(s, run.steps[i]));
        return;
      }
      if (brief) h.onBrief?.(brief);
      h.onDone?.();
    };
    timer = setTimeout(tick, 400);
  });
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}
