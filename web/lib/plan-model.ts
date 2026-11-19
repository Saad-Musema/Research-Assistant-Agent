import type { Direction, DirectionStatus, Evidence, NoveltyScope, PriorWork, ResearchPlan } from "./types";

export const SCOPE_LABEL: Record<NoveltyScope, string> = {
  library: "your library",
  "library+arxiv": "your library + arXiv",
};

/** Paper numbers by first appearance across the plan, one per doc_id. */
export function planReferences(plan: ResearchPlan): Map<string, number> {
  const byEid = new Map(plan.evidence.map((e) => [e.eid, e]));
  const refs = new Map<string, number>();
  const add = (docId: string | undefined) => {
    if (docId && !refs.has(docId)) refs.set(docId, refs.size + 1);
  };
  for (const d of plan.directions) {
    for (const eid of d.eids) add(byEid.get(eid)?.doc_id);
    for (const eid of d.novelty?.eids ?? []) add(byEid.get(eid)?.doc_id);
    for (const p of d.prior_work) add(p.doc_id);
  }
  return refs;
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
  if (/^not verified/i.test(reason)) {
    return { tone: "neutral", label: "Not verified", reason, prior };
  }
  if (nv.verdict === "novel") {
    return { tone: "ok", label: `No closer prior work found in ${SCOPE_LABEL[nv.scope]}`, reason, prior };
  }
  const p = headline(d);
  const first = evidence.find((e) => e.eid === nv.eids[0]);
  const title = p?.title ?? first?.title ?? null;
  const docId = p?.doc_id ?? first?.doc_id;
  const n = docId ? (refs.get(docId) ?? null) : null;
  const lead = nv.verdict === "done_before" ? "Done before" : "Incremental over";
  const label = `${lead}${title ? `: ${title}` : ""}${n != null ? ` [${n}]` : ""}`;
  return { tone: nv.verdict === "done_before" ? "bad" : "warn", label, reason, prior };
}

export function statusCounts(directions: Direction[]): Record<DirectionStatus | "all", number> {
  const c = { all: directions.length, draft: 0, approved: 0, rejected: 0 };
  for (const d of directions) c[d.status] += 1;
  return c;
}
