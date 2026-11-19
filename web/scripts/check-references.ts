// Run: node --experimental-strip-types scripts/check-references.ts
import assert from "node:assert/strict";
import { buildReferences } from "../lib/references.ts";

const ev = (eid: string, doc_id: string, page: number | null) => ({
  eid,
  chunk_id: `${doc_id}-${eid}`,
  doc_id,
  title: `Paper ${doc_id}`,
  page,
  text: "",
  source: "library" as const,
});

const cites = [ev("E1", "b", 4), ev("E2", "a", 2), ev("E3", "b", 9), ev("E4", "a", null)];
const { references, text } = buildReferences("X [E1]. Y [E2, E3]. Z [E4] [E9]. W [E1, E3, E1].", cites);

assert.deepEqual(
  references.map((r) => [r.n, r.docId, r.pages]),
  [
    [1, "b", [4, 9]],
    [2, "a", [2]],
  ],
);
assert.equal(text, "X \\[1, p.4\\]. Y \\[2, p.2\\] \\[1, p.9\\]. Z \\[2\\] [E9]. W \\[1, pp.4, 9\\].");
console.log("references ok");
