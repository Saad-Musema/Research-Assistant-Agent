import type { Evidence } from "./types";

export interface Reference {
  n: number;
  /** Paper key: `arxiv:<id>[:abstract]` and the bare library id both map to `<id>`. */
  docId: string;
  title: string;
  source: Evidence["source"];
  pages: number[];
  eids: string[];
}

// A citation run: consecutive bracketed E-id lists separated only by whitespace.
const RUN = /(?:\[\s*E[0-9]+(?:\s*[,;]\s*E[0-9]+)*\s*\]\s*)+/g;
const EID = /E[0-9]+/g;

export function paperKey(docId: string): string {
  if (!docId.startsWith("arxiv:")) return docId;
  const id = docId.slice("arxiv:".length);
  return id.endsWith(":abstract") ? id.slice(0, -":abstract".length) : id;
}

const eidsOf = (s: string): string[] => s.match(EID) ?? [];

function label(pagesByN: Map<number, number[]>): string {
  const parts = [...pagesByN.keys()]
    .sort((a, b) => a - b)
    .map((n) => {
      const pages = pagesByN.get(n) ?? [];
      if (!pages.length) return String(n);
      return `${n}, ${pages.length === 1 ? "p." : "pp."}${pages.join(", ")}`;
    });
  return `[${parts.join("; ")}]`;
}

/**
 * Numbers papers by first appearance in the answer and rewrites each citation
 * run as one label, e.g. `[1, pp.1, 6; 2, p.3]`. Runs with an unknown id stay
 * verbatim. Same rule as the backend export (tests/export/fixtures/citation_cases.json).
 */
export function buildReferences(
  answer: string,
  citations: Evidence[],
): { references: Reference[]; text: string } {
  const byEid = new Map(citations.map((c) => [c.eid, c]));
  const resolvable = (eids: string[]) => eids.every((e) => byEid.has(e));
  const refs = new Map<string, Reference>();

  for (const m of answer.matchAll(RUN)) {
    const eids = eidsOf(m[0]);
    if (!resolvable(eids)) continue;
    for (const eid of eids) {
      const ev = byEid.get(eid)!;
      const key = paperKey(ev.doc_id);
      let ref = refs.get(key);
      if (!ref) {
        ref = { n: refs.size + 1, docId: key, title: ev.title, source: ev.source, pages: [], eids: [] };
        refs.set(key, ref);
      }
      if (ev.source === "arxiv" || ev.doc_id.startsWith("arxiv:")) ref.source = "arxiv";
      if (!ref.eids.includes(eid)) ref.eids.push(eid);
      if (ev.page != null && !ref.pages.includes(ev.page)) ref.pages.push(ev.page);
    }
  }
  for (const r of refs.values()) r.pages.sort((a, b) => a - b);

  const text = answer.replace(RUN, (raw) => {
    const eids = eidsOf(raw);
    if (!resolvable(eids)) return raw;
    const pagesByN = new Map<number, number[]>();
    for (const eid of eids) {
      const ev = byEid.get(eid)!;
      const n = refs.get(paperKey(ev.doc_id))!.n;
      const found = pagesByN.get(n) ?? [];
      if (ev.page != null && !found.includes(ev.page)) found.push(ev.page);
      pagesByN.set(n, found.sort((a, b) => a - b));
    }
    return label(pagesByN) + raw.slice(raw.trimEnd().length);
  });

  return { references: [...refs.values()], text };
}
