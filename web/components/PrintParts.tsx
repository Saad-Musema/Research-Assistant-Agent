"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";
import { useDocs } from "@/lib/docs";
import type { Reference } from "@/lib/references";
import { arxivUrl } from "@/lib/run-model";

export function Section({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mt-7">
      <div className="mb-2.5 flex items-baseline justify-between gap-3 border-b border-line pb-1.5">
        <h2 className="eyebrow">{title}</h2>
        {aside && <span className="text-xs text-muted">{aside}</span>}
      </div>
      {children}
    </section>
  );
}

export function ReferenceList({ references }: { references: Reference[] }) {
  const docs = useDocs();
  if (!references.length) return null;
  return (
    <Section title="References" aside={`${references.length} paper${references.length === 1 ? "" : "s"}`}>
      <ol className="space-y-2.5 text-sm">
        {references.map((r) => {
          const meta = docs.get(r.docId);
          const link = arxivUrl(r.docId);
          return (
            <li key={r.docId} className="flex gap-3">
              <span className="w-7 shrink-0 text-right tabular-nums text-muted">[{r.n}]</span>
              <span className="min-w-0 leading-snug">
                <span className="font-medium">{meta?.title ?? r.title}</span>
                <span className="mt-0.5 block break-words text-xs text-muted">
                  {meta && meta.authors.length > 0 && (
                    <>
                      {meta.authors.slice(0, 3).join(", ")}
                      {meta.authors.length > 3 ? " et al." : ""}
                      {" · "}
                    </>
                  )}
                  {meta?.year && <>{meta.year} · </>}
                  {r.source === "arxiv" ? "arXiv" : "Library"} ·{" "}
                  <span className="font-mono">{link ?? r.docId}</span>
                  {r.pages.length > 0 && (
                    <>
                      {" "}
                      · cited on {r.pages.length === 1 ? "p." : "pp."} {r.pages.join(", ")}
                    </>
                  )}
                </span>
              </span>
            </li>
          );
        })}
      </ol>
    </Section>
  );
}

export function MethodsTable({ rows }: { rows: [string, string][] }) {
  return (
    <Section title="Methods">
      <table className="w-full table-fixed text-left text-[13px] leading-relaxed">
        <tbody className="divide-y divide-line">
          {rows.map(([k, v]) => (
            <tr key={k} className="align-top">
              <th scope="row" className="w-[26%] py-1.5 pr-3 font-medium text-muted">
                {k}
              </th>
              <td className="break-words py-1.5">{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  );
}

/** Opens the print dialog once `ready`; `?autoprint=0` skips it. */
export function useAutoPrint(ready: boolean) {
  const printed = useRef(false);
  useEffect(() => {
    if (!ready || printed.current) return;
    printed.current = true;
    if (new URLSearchParams(window.location.search).get("autoprint") === "0") return;
    const id = setTimeout(() => window.print(), 400);
    return () => clearTimeout(id);
  }, [ready]);
}

export function PrintBar({ backHref, backLabel }: { backHref: string; backLabel: string }) {
  return (
    <div className="mb-5 flex items-center justify-between gap-3 print:hidden">
      <Link href={backHref} className="text-xs text-muted hover:text-foreground">
        &larr; {backLabel}
      </Link>
      <button
        type="button"
        onClick={() => window.print()}
        className="rounded-lg bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-fg transition-opacity hover:opacity-90"
      >
        Print / Save as PDF
      </button>
    </div>
  );
}
