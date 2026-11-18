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
import healthFx from "../fixtures/health.json";
import runsFx from "../fixtures/runs.json";
import runDetailFx from "../fixtures/run-detail.json";
import libraryFx from "../fixtures/library.json";
import evalFx from "../fixtures/eval-latest.json";

export const USE_FIXTURES = process.env.NEXT_PUBLIC_USE_FIXTURES === "1";
export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export const REPLAY_INTERVAL_MS = 300;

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

const fxDetail = runDetailFx as unknown as RunDetail;

export function getHealth(): Promise<Health> {
  if (USE_FIXTURES) return Promise.resolve(healthFx as Health);
  return request<Health>("/api/health");
}

export function listRuns(): Promise<RunSummary[]> {
  if (USE_FIXTURES) return Promise.resolve(runsFx as RunSummary[]);
  return request<RunSummary[]>("/api/runs");
}

export async function getRun(runId: string): Promise<RunDetail> {
  if (USE_FIXTURES) {
    const known = (runsFx as RunSummary[]).some((r) => r.run_id === runId);
    if (!known) throw new ApiError(404, "run not found");
    const summary = (runsFx as RunSummary[]).find((r) => r.run_id === runId)!;
    if (runId === fxDetail.run.run_id) return fxDetail;
    // other fixture runs reuse the detail payload under their own header
    return {
      run: {
        ...fxDetail.run,
        run_id: runId,
        question: summary.question,
        created_at: summary.created_at,
        totals: summary.totals,
      },
      brief: summary.status
        ? { ...fxDetail.brief!, run_id: runId, question: summary.question, status: summary.status }
        : null,
    };
  }
  return request<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
}

export async function ask(
  question: string,
  arxivEnabled: boolean,
): Promise<{ run_id: string }> {
  if (USE_FIXTURES) {
    await sleep(150);
    return { run_id: fxDetail.run.run_id };
  }
  return request<{ run_id: string }>("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, arxiv_enabled: arxivEnabled }),
  });
}

export function getLibrary(): Promise<{ docs: LibraryDoc[] }> {
  if (USE_FIXTURES)
    return Promise.resolve(libraryFx as unknown as { docs: LibraryDoc[] });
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

export function getEvalLatest(): Promise<EvalReport> {
  if (USE_FIXTURES) return Promise.resolve(evalFx as unknown as EvalReport);
  return request<EvalReport>("/api/eval/latest");
}

/** Subscribe to a run's events. Returns an unsubscribe function. */
export function subscribeRun(runId: string, h: StreamHandlers): () => void {
  if (USE_FIXTURES) return mockStream(h);

  const es = new EventSource(
    `${API_URL}/api/runs/${encodeURIComponent(runId)}/events`,
  );
  let finished = false;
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
    if (!finished) {
      finish();
      h.onError?.("Connection to the run stream was lost");
    }
  });

  return () => {
    finished = true;
    es.close();
  };
}

function mockStream(h: StreamHandlers): () => void {
  const { run, brief } = fxDetail;
  let i = 0;
  let stopped = false;
  const timer = setInterval(() => {
    if (stopped) return;
    if (i < run.steps.length) {
      h.onStep?.(run.steps[i++]);
      return;
    }
    clearInterval(timer);
    if (brief) h.onBrief?.(brief);
    h.onDone?.();
  }, REPLAY_INTERVAL_MS);
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}
