"use client";

import { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { getRun } from "@/lib/api";
import { DocsProvider } from "@/lib/docs";
import { fmtDate } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { methodsRows } from "@/lib/methods";
import { buildReferences, paperKey } from "@/lib/references";
import { groupTasks } from "@/lib/run-model";
import type { Brief, Critique, Run } from "@/lib/types";
import { MethodsTable, PrintBar, ReferenceList, Section, useAutoPrint } from "./PrintParts";
import StatusBadge from "./StatusBadge";

function Claims({ critique, unsupported }: { critique: Critique | null; unsupported: string[] }) {
  if (!critique) {
    if (!unsupported.length) return null;
    return (
      <Section title="Claims the Critic flagged">
        <ul className="space-y-1.5 text-sm">
          {unsupported.map((c, i) => (
            <li key={i} className="flex gap-2">
              <span className="text-bad" aria-hidden>
                ✗
              </span>
              <span>{c}</span>
            </li>
          ))}
        </ul>
      </Section>
    );
  }
  const ok = critique.verdicts.filter((v) => v.supported).length;
  const issues = [
    critique.invalid_citations.length ? `${critique.invalid_citations.length} invalid citations` : null,
    critique.quote_mismatches.length ? `${critique.quote_mismatches.length} quote mismatches` : null,
  ].filter(Boolean);
  return (
    <Section title={`Claims check · ${ok} of ${critique.verdicts.length} verified`} aside={issues.join(" · ")}>
      <ul className="divide-y divide-line">
        {critique.verdicts.map((v, i) => (
          <li key={i} className="flex gap-2.5 py-2 first:pt-0">
            <span
              className={`mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full text-[11px] font-bold ${
                v.supported ? "bg-ok/15 text-ok" : "bg-bad/15 text-bad"
              }`}
            >
              {v.supported ? "✓" : "✗"}
            </span>
            <span className="min-w-0 text-sm leading-relaxed">
              {v.claim}
              <span className="mt-0.5 block text-[13px] text-muted">{v.reason}</span>
            </span>
          </li>
        ))}
      </ul>
    </Section>
  );
}

function Report({ brief, critique, run }: { brief: Brief; critique: Critique | null; run: Run }) {
  const { references, text } = useMemo(
    () => buildReferences(brief.answer_markdown, brief.citations),
    [brief.answer_markdown, brief.citations],
  );
  const byDoc = useMemo(() => new Map(references.map((r) => [r.docId, r.n])), [references]);

  return (
    <>
      {brief.degraded_reason && (
        <p className="mt-4 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-sm text-warn">
          Degraded run ({brief.degraded_reason}). Parts of this brief may be missing or unchecked.
        </p>
      )}

      <Section title="Answer">
        <div className="prose-brief">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
        </div>
      </Section>

      <Claims critique={critique} unsupported={brief.unsupported_claims} />

      <ReferenceList references={references} />

      {brief.comparison.length > 0 && (
        <Section title="Comparison" aside={`${brief.comparison.length} papers`}>
          <table className="w-full table-fixed text-left text-[13px] leading-relaxed">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="w-[19%] py-1.5 pr-3 font-medium">Paper</th>
                <th className="px-3 py-1.5 font-medium">Method</th>
                <th className="px-3 py-1.5 font-medium">Data</th>
                <th className="px-3 py-1.5 font-medium">Result</th>
                <th className="w-[9%] py-1.5 pl-3 font-medium">Ref</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {brief.comparison.map((row, i) => {
                const refs = [
                  ...new Set(
                    row.eids
                      .map((e) => brief.citations.find((c) => c.eid === e)?.doc_id)
                      .map((d) => (d ? byDoc.get(paperKey(d)) : undefined))
                      .filter((n): n is number => n != null),
                  ),
                ].sort((a, b) => a - b);
                return (
                  <tr key={i} className="align-top">
                    <td className="break-words py-2 pr-3 font-medium">{row.paper}</td>
                    <td className="break-words px-3 py-2">{row.method}</td>
                    <td className="break-words px-3 py-2">{row.data}</td>
                    <td className="break-words px-3 py-2">{row.result}</td>
                    <td className="py-2 pl-3 tabular-nums text-muted">
                      {refs.length ? refs.map((n) => `[${n}]`).join(" ") : "-"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Section>
      )}

      {brief.gaps.length > 0 && (
        <Section title="What the evidence does not cover">
          <ul className="list-disc space-y-1 pl-5 text-[13px] leading-relaxed text-muted">
            {brief.gaps.map((g, i) => (
              <li key={i}>{g}</li>
            ))}
          </ul>
        </Section>
      )}

      <MethodsTable rows={methodsRows(run, critique)} />
    </>
  );
}

function Body({ runId }: { runId: string }) {
  const { data, error, loading } = useFetch(() => getRun(runId), runId);
  const view = useMemo(() => (data ? groupTasks(data.run.steps) : null), [data]);
  const brief = data?.brief ?? view?.brief ?? null;
  const ready = !!data && !data.running && !!brief;

  useAutoPrint(ready);

  if (loading) return <p className="text-sm text-muted">Loading...</p>;
  if (error || !data) {
    return (
      <p role="alert" className="text-sm text-bad">
        {error?.message ?? "Run not found"}
      </p>
    );
  }
  if (data.running) return <p className="text-sm text-muted">This run is still in progress. Reload when it finishes.</p>;

  return (
    <>
      <PrintBar backHref={`/runs/${encodeURIComponent(runId)}`} backLabel="Back to run" />

      <header>
        <p className="mb-1.5 text-xs text-muted">
          Research Crew · {fmtDate(data.run.created_at)} · <span className="font-mono">{data.run.run_id}</span>
        </p>
        <h1 className="text-balance text-2xl font-semibold leading-snug tracking-tight">{data.run.question}</h1>
        {brief && (
          <div className="mt-2.5 text-[13px]">
            <StatusBadge status={brief.status} />
          </div>
        )}
      </header>

      {brief ? (
        <Report brief={brief} critique={view?.critique ?? null} run={data.run} />
      ) : (
        <p className="mt-6 text-sm text-muted">This run has no brief.</p>
      )}
    </>
  );
}

export default function PrintView({ runId }: { runId: string }) {
  return (
    <DocsProvider>
      <article className="print-sheet mx-auto max-w-[820px] rounded-2xl border border-line bg-surface p-6 md:p-10 print:border-0 print:p-0">
        <Body runId={runId} />
      </article>
    </DocsProvider>
  );
}
