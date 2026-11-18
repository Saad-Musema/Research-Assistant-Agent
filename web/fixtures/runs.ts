import type { RunDetail, RunSummary } from "../lib/types";
import bert from "./run-bert";
import pcCl from "./run-pc-cl";
import pcClCached from "./run-pc-cl-cached";

/** Recorded runs, newest first. */
export const details: RunDetail[] = [bert, pcCl, pcClCached];

const fixture: RunSummary[] = details.map((d) => ({
  run_id: d.run.run_id,
  question: d.run.question,
  created_at: d.run.created_at,
  status: d.brief?.status ?? null,
  totals: d.run.totals,
}));

export default fixture;
