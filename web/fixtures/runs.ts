import type { RunDetail, RunSummary } from "../lib/types";
import { experimentRuns } from "./experiment";
import bert from "./run-bert";
import pcCl from "./run-pc-cl";
import pcClCached from "./run-pc-cl-cached";

/** Recorded runs, newest first. */
export const details: RunDetail[] = [bert, pcCl, pcClCached];

const fixture: RunSummary[] = [
  ...experimentRuns.map((e) => ({
    run_id: e.run.run_id,
    question: e.run.question,
    created_at: e.run.created_at,
    status: null,
    totals: e.run.totals,
    kind: "experiment" as const,
  })),
  ...details.map((d) => ({
    run_id: d.run.run_id,
    question: d.run.question,
    created_at: d.run.created_at,
    status: d.brief?.status ?? null,
    totals: d.run.totals,
  })),
];

export default fixture;
