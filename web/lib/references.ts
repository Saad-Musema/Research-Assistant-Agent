import type { Evidence } from "./types";

export interface Reference {
  n: number;
  docId: string;
  title: string;
  source: Evidence["source"];
  pages: number[];
}

const CITE_GROUP = /\[(E\d+(?:\s*,\s*E\d+)*)\]/g;

/**
 * Numbers papers by first citation in the answer, one per doc_id, and rewrites
 * `[E1, E2]` groups as `[n, p.X]` labels (same rule as the backend export).
 */
export function buildReferences(
  answer: string,
  citations: Evidence[],
): { references: Reference[]; text: string } {
  const byEid = new Map(citations.map((c) => [c.eid, c]));
  const byDoc = new Map<string, Reference>();
  const references: Reference[] = [];

  const text = answer.replace(CITE_GROUP, (match, group: string) => {
    // Per paper within one group, pages merged into a single label.
    const groupPages = new Map<Reference, number[]>();
    for (const eid of group.split(",").map((e) => e.trim())) {
      const ev = byEid.get(eid);
      if (!ev) return match;
      let ref = byDoc.get(ev.doc_id);
      if (!ref) {
        ref = { n: references.length + 1, docId: ev.doc_id, title: ev.title, source: ev.source, pages: [] };
        byDoc.set(ev.doc_id, ref);
        references.push(ref);
      }
      if (ev.page != null && !ref.pages.includes(ev.page)) ref.pages.push(ev.page);
      const pages = groupPages.get(ref) ?? [];
      if (ev.page != null && !pages.includes(ev.page)) pages.push(ev.page);
      groupPages.set(ref, pages);
    }
    // Brackets are escaped so markdown never reads a label as a link reference.
    const labels = [...groupPages].map(([ref, pages]) => {
      const sorted = [...pages].sort((x, y) => x - y);
      const where = sorted.length ? `, ${sorted.length === 1 ? "p." : "pp."}${sorted.join(", ")}` : "";
      return `\\[${ref.n}${where}\\]`;
    });
    return labels.join(" ");
  });

  for (const r of references) r.pages.sort((a, b) => a - b);
  return { references, text };
}
