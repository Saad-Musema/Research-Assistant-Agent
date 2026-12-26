// Run: node --experimental-strip-types scripts/check-references.ts
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildReferences } from "../lib/references.ts";
import type { Evidence } from "../lib/types.ts";

interface Case {
  name: string;
  answer: string;
  evidence: Evidence[];
  expected_text: string;
  expected_references: { n: number; doc_id: string; pages: number[] }[];
}

const path = new URL("../../tests/export/fixtures/citation_cases.json", import.meta.url);
const { cases } = JSON.parse(readFileSync(path, "utf8")) as { cases: Case[] };
assert.ok(cases.length > 0, "no cases loaded");

for (const c of cases) {
  const { references, text } = buildReferences(c.answer, c.evidence);
  assert.equal(text, c.expected_text, `${c.name}: text`);
  assert.deepEqual(
    references.map((r) => ({ n: r.n, doc_id: r.docId, pages: r.pages })),
    c.expected_references,
    `${c.name}: references`,
  );
}
console.log("references ok");
