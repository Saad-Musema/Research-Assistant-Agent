"use client";

import { useMemo, useState } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { useDocs } from "@/lib/docs";
import { arxivUrl, groupSources } from "@/lib/run-model";
import type { Brief, Critique } from "@/lib/types";
import CitationChip from "./CitationChip";
import ComparisonTable from "./ComparisonTable";

const CITE_GROUP = /\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]/g;

/** Turn `[E1]` / `[E1, E2]` / `[E1; E2]` into markdown links with a `cite:` scheme. */
export function linkCitations(md: string): string {
  return md.replace(CITE_GROUP, (_, group: string) =>
    group
      .split(/[,;]/)
      .map((e) => e.trim())
      .map((e) => `[${e}](cite:${e})`)
      .join(" "),
  );
}

function SectionHead({ children, aside }: { children: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <div className="mb-3 flex items-baseline justify-between gap-3">
      <h3 className="eyebrow">{children}</h3>
      {aside && <span className="text-xs text-muted">{aside}</span>}
    </div>
  );
}

function Card({
  children,
  className = "",
  label,
}: {
  children: React.ReactNode;
  className?: string;
  label: string;
}) {
  return (
    <section
      aria-label={label}
      className={`step-in rounded-2xl border border-line bg-surface p-5 md:p-6 ${className}`}
    >
      {children}
    </section>
  );
}

export function BriefSkeleton({ stage }: { stage: string }) {
  return (
    <Card label="Brief (in progress)">
      <div className="mb-5 flex items-center gap-2.5">
        <span className="ring-pulse h-2 w-2 rounded-full bg-accent" />
        <p className="text-sm font-medium">{stage}</p>
      </div>
      <div className="space-y-3" aria-hidden>
        <div className="skeleton h-3.5 w-11/12" />
        <div className="skeleton h-3.5 w-full" />
        <div className="skeleton h-3.5 w-10/12" />
        <div className="skeleton mt-5 h-3.5 w-9/12" />
        <div className="skeleton h-3.5 w-full" />
        <div className="skeleton h-3.5 w-7/12" />
      </div>
    </Card>
  );
}

function ClaimsCheck({ critique, unsupported }: { critique: Critique | null; unsupported: string[] }) {
  const [openIdx, setOpenIdx] = useState<number | null>(null);
  if (!critique) {
    if (!unsupported.length) return null;
    return (
      <Card label="Claims check">
        <SectionHead>Claims the Critic flagged</SectionHead>
        <ul className="space-y-2 text-sm">
          {unsupported.map((c, i) => (
            <li key={i} className="flex gap-2.5">
              <span className="mt-0.5 text-bad" aria-hidden>
                ✗
              </span>
              <span>{c}</span>
            </li>
          ))}
        </ul>
      </Card>
    );
  }
  const total = critique.verdicts.length;
  const ok = critique.verdicts.filter((v) => v.supported).length;
  const issues = [
    critique.invalid_citations.length
      ? `${critique.invalid_citations.length} invalid citation${critique.invalid_citations.length === 1 ? "" : "s"}`
      : null,
    critique.quote_mismatches.length
      ? `${critique.quote_mismatches.length} quote mismatch${critique.quote_mismatches.length === 1 ? "" : "es"}`
      : null,
  ].filter(Boolean);

  return (
    <Card label="Claims check">
      <SectionHead aside={issues.length ? issues.join(" · ") : undefined}>
        Claims check · {ok} of {total} verified
      </SectionHead>
      <ul className="divide-y divide-line">
        {critique.verdicts.map((v, i) => {
          const open = openIdx === i;
          return (
            <li key={i} className="py-3 first:pt-0 last:pb-0">
              <button
                type="button"
                aria-expanded={open}
                onClick={() => setOpenIdx(open ? null : i)}
                className="flex w-full items-start gap-3 text-left"
              >
                <span
                  aria-label={v.supported ? "Supported" : "Not supported"}
                  className={`mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full text-[11px] font-bold ${
                    v.supported ? "bg-ok/15 text-ok" : "bg-bad/15 text-bad"
                  }`}
                >
                  {v.supported ? "✓" : "✗"}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-sm leading-relaxed">{v.claim}</span>
                  <span
                    className={`mt-1 block text-[13px] leading-relaxed text-muted ${open ? "" : "line-clamp-2"}`}
                  >
                    {v.reason}
                  </span>
                </span>
              </button>
              {v.follow_up_query && (
                <p className="ml-8 mt-2 flex flex-wrap items-center gap-2 text-xs text-muted">
                  Follow-up search
                  <span className="rounded-lg border border-line bg-surface-2 px-2 py-0.5 text-[12px] leading-snug text-foreground/80">
                    {v.follow_up_query}
                  </span>
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

function Sources({ brief }: { brief: Brief }) {
  const docs = useDocs();
  const groups = useMemo(() => groupSources(brief), [brief]);
  if (!groups.length) return null;
  return (
    <Card label="Sources">
      <SectionHead aside={`${brief.citations.length} passages`}>
        Sources · {groups.length} paper{groups.length === 1 ? "" : "s"}
      </SectionHead>
      <ul className="divide-y divide-line">
        {groups.map((g) => {
          const meta = docs.get(g.docId);
          const link = arxivUrl(g.docId);
          return (
            <li key={g.docId} className="flex items-start gap-3 py-3 first:pt-0 last:pb-0">
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium leading-snug">{g.title}</p>
                <p className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
                  <span className="rounded bg-surface-2 px-1.5 py-0.5 font-medium">
                    {g.origin === "arxiv" ? "arXiv" : "Library"}
                  </span>
                  {meta?.year && <span>{meta.year}</span>}
                  {meta && meta.authors.length > 0 && (
                    <span>{meta.authors.slice(0, 3).join(", ")}{meta.authors.length > 3 ? " et al." : ""}</span>
                  )}
                  <span className="font-mono">{g.docId}</span>
                  {g.pages.length > 0 && (
                    <span>
                      cited on {g.pages.length === 1 ? "p." : "pp."} {g.pages.join(", ")}
                    </span>
                  )}
                </p>
              </div>
              <div className="flex shrink-0 flex-wrap items-center justify-end gap-0.5 pt-0.5">
                {g.eids.map((e) => (
                  <CitationChip key={e} eid={e} evidence={brief.citations.find((c) => c.eid === e)} />
                ))}
                {link && (
                  <a
                    href={link}
                    target="_blank"
                    rel="noreferrer noopener"
                    aria-label={`Open ${g.title} on arXiv`}
                    className="ml-1.5 rounded px-1 text-xs text-muted hover:text-accent"
                  >
                    ↗
                  </a>
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

export default function BriefPanel({ brief, critique }: { brief: Brief; critique: Critique | null }) {
  const byEid = useMemo(() => new Map(brief.citations.map((c) => [c.eid, c])), [brief.citations]);
  const source = useMemo(() => linkCitations(brief.answer_markdown), [brief.answer_markdown]);

  return (
    <div className="space-y-4">
      {brief.degraded_reason && (
        <p
          role="alert"
          className="flex gap-2.5 rounded-xl border border-warn/30 bg-warn/10 px-4 py-3 text-sm text-warn"
        >
          <span aria-hidden>⚠</span>
          <span>
            Degraded run ({brief.degraded_reason}). Parts of this brief may be missing or unchecked.
          </span>
        </p>
      )}

      <Card label="Answer">
        <SectionHead aside={`${new Set(brief.citations.map((c) => c.eid)).size} cited passages`}>
          Answer
        </SectionHead>
        <div className="prose-brief">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            urlTransform={(url) => (url.startsWith("cite:") ? url : defaultUrlTransform(url))}
            components={{
              a: ({ href, children }) => {
                if (href?.startsWith("cite:")) {
                  const eid = href.slice(5);
                  return <CitationChip eid={eid} evidence={byEid.get(eid)} />;
                }
                return (
                  <a href={href} target="_blank" rel="noreferrer noopener">
                    {children}
                  </a>
                );
              },
            }}
          >
            {source}
          </ReactMarkdown>
        </div>
      </Card>

      <ClaimsCheck critique={critique} unsupported={brief.unsupported_claims} />
      <Sources brief={brief} />

      {brief.comparison.length > 0 && (
        <Card label="Comparison">
          <SectionHead aside={`${brief.comparison.length} papers`}>Comparison</SectionHead>
          <ComparisonTable rows={brief.comparison} citations={brief.citations} />
        </Card>
      )}

      {brief.gaps.length > 0 && (
        <section
          aria-label="Gaps"
          className="step-in rounded-2xl border border-dashed border-line-strong bg-surface-2/60 p-5"
        >
          <h3 className="eyebrow mb-2">What the evidence does not cover</h3>
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] leading-relaxed text-muted">
            {brief.gaps.map((g, i) => (
              <li key={i}>{g}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
