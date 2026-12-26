import { buildReferences, paperKey, type Reference } from "./references";
import type { Direction, DirectionStatus, Evidence, NoveltyScope, PriorWork, ResearchPlan } from "./types";

export const SCOPE_LABEL: Record<NoveltyScope, string> = {
  library: "your library",
  "library+arxiv": "your library + arXiv",
};

/** E-ids in reading order: each direction's evidence, novelty evidence, then prior work. */
function appearance(plan: ResearchPlan): string[] {
  const order: string[] = [];
  for (const d of plan.directions) {
    order.push(...d.eids, ...(d.novelty?.eids ?? []));
    for (const p of d.prior_work) order.push(...p.eids);
  }
  return [...new Set(order)];
}

/** Plan references, numbered like the backend plan export (`|` keeps each id its own run). */
export function planReferenceList(plan: ResearchPlan): Reference[] {
  const answer = appearance(plan)
    .map((e) => `[${e}]`)
    .join(" | ");
  return buildReferences(answer, plan.evidence).references;
}

/** Paper numbers keyed by paper key (see `paperKey`). */
export function planReferences(plan: ResearchPlan): Map<string, number> {
  return new Map(planReferenceList(plan).map((r) => [r.docId, r.n]));
}

export type NoveltyTone = "bad" | "warn" | "ok" | "neutral";

export interface NoveltyView {
  tone: NoveltyTone;
  /** Badge text, e.g. "Done before: <title> [2]". */
  label: string;
  reason: string;
  prior: PriorWork[];
}

/** The prior work a verdict points at: the one sharing an E-id with the verdict, else the first. */
function headline(d: Direction): PriorWork | null {
  const cited = new Set(d.novelty?.eids ?? []);
  return d.prior_work.find((p) => p.eids.some((e) => cited.has(e))) ?? d.prior_work[0] ?? null;
}

export function noveltyView(
  d: Direction,
  refs: Map<string, number>,
  evidence: Evidence[],
): NoveltyView | null {
  const nv = d.novelty;
  if (!nv) return null;
  const { reason } = nv;
  const prior = d.prior_work;
  const unverified = nv.verified === undefined ? /^not verified/i.test(reason) : !nv.verified;
  if (unverified) {
    return { tone: "neutral", label: "Not verified", reason, prior };
  }
  if (nv.verdict === "novel") {
    return { tone: "ok", label: `No closer prior work found in ${SCOPE_LABEL[nv.scope]}`, reason, prior };
  }
  const p = headline(d);
  const first = evidence.find((e) => e.eid === nv.eids[0]);
  const title = p?.title ?? first?.title ?? null;
  const docId = p?.doc_id ?? first?.doc_id;
  const n = docId ? (refs.get(paperKey(docId)) ?? null) : null;
  const lead = nv.verdict === "done_before" ? "Done before" : "Incremental over";
  const label = `${lead}${title ? `: ${title}` : ""}${n != null ? ` [${n}]` : ""}`;
  return { tone: nv.verdict === "done_before" ? "bad" : "warn", label, reason, prior };
}

export function statusCounts(directions: Direction[]): Record<DirectionStatus | "all", number> {
  const c = { all: directions.length, draft: 0, approved: 0, rejected: 0 };
  for (const d of directions) c[d.status] += 1;
  return c;
}
