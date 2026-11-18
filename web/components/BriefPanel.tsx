"use client";

import { useMemo } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Brief } from "@/lib/types";
import CitationChip from "./CitationChip";
import ComparisonTable from "./ComparisonTable";
import StatusBadge from "./StatusBadge";

const CITE_GROUP = /\[(E\d+(?:\s*,\s*E\d+)*)\]/g;

/** Turn `[E1]` / `[E1, E2]` into markdown links with a `cite:` scheme. */
export function linkCitations(md: string): string {
  return md.replace(CITE_GROUP, (_, group: string) =>
    group
      .split(",")
      .map((e) => e.trim())
      .map((e) => `[${e}](cite:${e})`)
      .join(" "),
  );
}

export default function BriefPanel({ brief }: { brief: Brief }) {
  const byEid = useMemo(
    () => new Map(brief.citations.map((c) => [c.eid, c])),
    [brief.citations],
  );
  const source = useMemo(() => linkCitations(brief.answer_markdown), [brief.answer_markdown]);

  return (
    <section
      aria-label="Brief"
      className="step-in rounded-xl border border-line bg-surface p-5 shadow-sm"
    >
      <header className="mb-3 flex flex-wrap items-center gap-3">
        <h2 className="text-base font-semibold">Brief</h2>
        <StatusBadge status={brief.status} />
        <span className="text-xs text-muted">
          {brief.citations.length} citation{brief.citations.length === 1 ? "" : "s"}
        </span>
      </header>

      {brief.degraded_reason && (
        <p
          role="alert"
          className="mb-3 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-sm text-warn"
        >
          Degraded run: {brief.degraded_reason}. Parts of this brief may be missing or unchecked.
        </p>
      )}

      <div className="prose-brief">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          urlTransform={(url) =>
            url.startsWith("cite:") ? url : defaultUrlTransform(url)
          }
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

      {brief.comparison.length > 0 && (
        <div className="mt-5">
          <h3 className="mb-2 text-sm font-semibold">Comparison</h3>
          <ComparisonTable rows={brief.comparison} citations={brief.citations} />
        </div>
      )}

      <div className="mt-5 grid gap-4 md:grid-cols-2">
        {brief.gaps.length > 0 && (
          <div>
            <h3 className="mb-1.5 text-sm font-semibold">Gaps</h3>
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
              {brief.gaps.map((g, i) => (
                <li key={i}>{g}</li>
              ))}
            </ul>
          </div>
        )}
        {brief.unsupported_claims.length > 0 && (
          <div className="rounded-lg border border-warn/30 bg-warn/10 p-3">
            <h3 className="mb-1.5 text-sm font-semibold text-warn">Critic flagged</h3>
            <ul className="list-disc space-y-1 pl-5 text-sm">
              {brief.unsupported_claims.map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
}
