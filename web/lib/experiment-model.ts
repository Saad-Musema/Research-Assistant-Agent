import type {
  CodeRegion,
  ExperimentRecord,
  ExperimentSpec,
  ExperimentStatus,
  RunResultOut,
} from "./types";

export type VerdictKey = "supported" | "refuted" | "inconclusive" | "invalid" | "failed" | "running";
export type VerdictTone = "ok" | "bad" | "neutral" | "warn" | "fail" | "accent";

export interface VerdictView {
  key: VerdictKey;
  label: string;
  tone: VerdictTone;
  /** Why an experiment is invalid or failed. */
  reason: string | null;
  /** True when the verdict rests on seeds and needs the statistical-power caveat. */
  hasPower: boolean;
}

const PROGRESS_LABEL: Record<ExperimentStatus, string> = {
  queued: "Queued",
  writing: "Writing code",
  smoke: "Smoke test",
  fixing: "Fixing code",
  running: "Running",
  judging: "Judging",
  done: "Done",
  failed: "Failed",
  invalid: "Invalid",
};

const VERDICT_LABEL = {
  supported: "Supported",
  refuted: "Refuted",
  inconclusive: "Inconclusive",
} as const;

const VERDICT_TONE = { supported: "ok", refuted: "bad", inconclusive: "neutral" } as const;

export function verdictView(r: Pick<ExperimentRecord, "status" | "verdict" | "reason">): VerdictView {
  if (r.status === "invalid" || r.status === "failed") {
    return {
      key: r.status,
      label: PROGRESS_LABEL[r.status],
      tone: r.status === "invalid" ? "warn" : "fail",
      reason: r.reason,
      hasPower: false,
    };
  }
  if (r.status === "done") {
    const v = r.verdict ?? "inconclusive";
    return { key: v, label: VERDICT_LABEL[v], tone: VERDICT_TONE[v], reason: null, hasPower: true };
  }
  return { key: "running", label: PROGRESS_LABEL[r.status], tone: "accent", reason: null, hasPower: false };
}

export const isFinished = (status: ExperimentStatus) =>
  status === "done" || status === "failed" || status === "invalid";

export function seedCount(r: Pick<ExperimentRecord, "summary" | "results">): number {
  const fromSummary = Math.max(0, ...r.summary.map((s) => s.n));
  return fromSummary || new Set(r.results.map((x) => x.seed)).size || 3;
}

const CAVEAT = /\s*3 seeds, low statistical power\.?\s*$/i;
/** The critic appends its caveat to the text; the badge shows it as its own line. */
export const stripCaveat = (text: string) => text.replace(CAVEAT, "").trim();

/** The Library document id the finished experiment is ingested under. */
export const citedAs = (r: Pick<ExperimentRecord, "experiment_id">) =>
  r.experiment_id.startsWith("exp-") ? r.experiment_id : `exp-${r.experiment_id}`;

export const METRIC_LABEL = { acc: "ACC", bwt: "BWT", forgetting: "Forgetting" } as const;
export type MetricKey = keyof typeof METRIC_LABEL;
export const METRICS: MetricKey[] = ["acc", "bwt", "forgetting"];

export const BENCHMARK_LABEL: Record<ExperimentSpec["benchmark"], string> = {
  split_mnist: "Split MNIST",
  permuted_mnist: "Permuted MNIST",
};
export const BACKEND_LABEL: Record<ExperimentSpec["backend"], string> = {
  fabricpc: "FabricPC",
  torch: "PyTorch",
};

const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

/** Mean of each metric over a condition's seeds. */
export function conditionMeans(results: RunResultOut[], name: string): Record<MetricKey, number | null> {
  const rows = results.filter((r) => r.condition === name);
  const pick = (k: MetricKey) => mean(rows.map((r) => r[k]).filter(finite));
  return { acc: pick("acc"), bwt: pick("bwt"), forgetting: pick("forgetting") };
}

/** Element-wise mean of the accuracy matrices over seeds; null when none are usable. */
export function meanMatrix(results: RunResultOut[], name: string): number[][] | null {
  const ms = results
    .filter((r) => r.condition === name && r.acc_matrix.length > 0)
    .map((r) => r.acc_matrix);
  if (!ms.length) return null;
  const t = ms[0].length;
  const ok = ms.filter((m) => m.length === t && m.every((row) => row.length === t));
  if (!ok.length) return null;
  return Array.from({ length: t }, (_, i) =>
    Array.from({ length: t }, (_, j) => {
      const vals = ok.map((m) => m[i][j]).filter(finite);
      return mean(vals) ?? Number.NaN;
    }),
  );
}

/** Share of the accent colour mixed into a heatmap cell; capped so the foreground text stays readable. */
export function heatShare(v: number): number {
  const n = Math.min(1, Math.max(0, (v - 0.45) / 0.55));
  return Math.round(6 + n * 49);
}

export const fmtFixed = (v: number | null | undefined, digits = 3) =>
  v == null || !Number.isFinite(v) ? "-" : v.toFixed(digits);

export const fmtSigned = (v: number | null | undefined, digits = 3) =>
  v == null || !Number.isFinite(v) ? "-" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;

export const REGION_LABEL: Record<CodeRegion, string> = {
  model: "model",
  train_task: "train_task",
};
