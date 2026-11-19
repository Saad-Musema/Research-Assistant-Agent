"use client";

import { useEffect, useId, useRef, useState } from "react";
import { USE_FIXTURES, exportUrl, planExportUrl, type ExportFormat } from "@/lib/api";

const ITEMS: { label: string; hint: string; format: ExportFormat }[] = [
  { label: "Markdown", hint: ".md", format: "md" },
  { label: "BibTeX", hint: ".bib", format: "bib" },
  { label: "HTML snapshot", hint: ".html", format: "html" },
];

const PLAN_ITEMS = ITEMS.filter((it) => it.format !== "bib");

const ITEM =
  "flex w-full items-center justify-between gap-6 rounded-md px-2.5 py-1.5 text-left text-sm transition-colors hover:bg-surface-2 focus-visible:bg-surface-2";

/** Exports a saved run, or a saved plan when `planId` is given. */
export default function ExportMenu({ runId, planId }: { runId?: string; planId?: string }) {
  const items = planId ? PLAN_ITEMS : ITEMS;
  const href = (format: ExportFormat) =>
    planId ? planExportUrl(planId, format as "md" | "html") : exportUrl(runId ?? "", format);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const menuId = useId();

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={menuId}
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium transition-colors hover:bg-surface-2"
      >
        Export
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden>
          <path d="M2 3.5l3 3 3-3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      {open && (
        <div
          id={menuId}
          role="menu"
          aria-label={planId ? "Export this plan" : "Export this run"}
          className="step-in absolute right-0 z-30 mt-1.5 w-52 rounded-xl border border-line bg-surface p-1 shadow-lg"
        >
          {items.map((it) =>
            USE_FIXTURES ? (
              <button
                key={it.format}
                type="button"
                role="menuitem"
                disabled
                title="Export needs the API"
                className={`${ITEM} cursor-not-allowed opacity-40 hover:bg-transparent`}
              >
                {it.label}
                <span className="font-mono text-xs text-muted">{it.hint}</span>
              </button>
            ) : (
              <a
                key={it.format}
                role="menuitem"
                href={href(it.format)}
                download
                onClick={() => setOpen(false)}
                className={ITEM}
              >
                {it.label}
                <span className="font-mono text-xs text-muted">{it.hint}</span>
              </a>
            ),
          )}
          <div role="separator" className="my-1 border-t border-line" />
          {planId ? (
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setOpen(false);
                setTimeout(() => window.print(), 50);
              }}
              className={ITEM}
            >
              PDF
              <span className="text-xs text-muted">print</span>
            </button>
          ) : (
            <a
              role="menuitem"
              href={`/runs/${encodeURIComponent(runId ?? "")}/print`}
              target="_blank"
              rel="noopener"
              onClick={() => setOpen(false)}
              className={ITEM}
            >
              PDF
              <span className="text-xs text-muted">print ↗</span>
            </a>
          )}
        </div>
      )}
    </div>
  );
}
