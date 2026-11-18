"use client";

import { useEffect, useId, useRef, useState } from "react";
import { useDocs } from "@/lib/docs";
import { arxivUrl } from "@/lib/run-model";
import type { Evidence } from "@/lib/types";

const SOURCE_LABEL = { library: "Library", arxiv: "arXiv" } as const;

function clipText(s: string, n: number): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n).trimEnd()}…` : t;
}

export default function CitationChip({ eid, evidence }: { eid: string; evidence?: Evidence }) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const pinned = useRef(false);
  const ref = useRef<HTMLSpanElement>(null);
  const cardId = useId();
  const docs = useDocs();

  useEffect(() => {
    if (!open) return;
    const close = () => {
      pinned.current = false;
      setOpen(false);
    };
    window.addEventListener("scroll", close, true);
    const onDoc = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        pinned.current = false;
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDoc);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      window.removeEventListener("scroll", close, true);
    };
  }, [open]);

  if (!evidence) {
    return (
      <span
        title="No matching evidence"
        className="mx-0.5 inline-block rounded border border-dashed border-line-strong px-1.5 text-xs text-muted"
      >
        {eid}
      </span>
    );
  }

  const meta = docs.get(evidence.doc_id);
  const link = arxivUrl(evidence.doc_id);
  const show = () => {
    const r = ref.current?.getBoundingClientRect();
    if (r) {
      const w = Math.min(416, window.innerWidth * 0.82);
      const left = Math.max(12, Math.min(r.left, window.innerWidth - w - 12));
      // Open above when there is no room below.
      const top = r.bottom + 260 > window.innerHeight ? Math.max(8, r.top - 250) : r.bottom + 6;
      setPos({ top, left });
    }
    setOpen(true);
  };

  return (
    <span
      ref={ref}
      className="relative mx-[1px] inline-block align-baseline"
      onMouseEnter={show}
      onMouseLeave={() => {
        if (!pinned.current) setOpen(false);
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) {
          pinned.current = false;
          setOpen(false);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          pinned.current = false;
          setOpen(false);
        }
      }}
    >
      <button
        type="button"
        data-cite
        aria-expanded={open}
        aria-describedby={open ? cardId : undefined}
        aria-label={`Evidence ${eid}: ${evidence.title}`}
        onFocus={show}
        onClick={() => {
          pinned.current = !pinned.current;
          if (pinned.current) show();
          else setOpen(false);
        }}
        className="rounded-md bg-accent/12 px-1.5 py-px text-[11px] font-semibold tabular-nums text-accent transition-colors hover:bg-accent/25"
      >
        {eid}
      </button>
      {open && (
        <span
          id={cardId}
          role="tooltip"
          style={{ top: pos.top, left: pos.left }}
          className="step-in fixed z-50 block w-[26rem] max-w-[82vw] rounded-xl border border-line bg-surface p-3.5 text-left text-xs font-normal leading-relaxed text-foreground shadow-xl"
        >
          <span className="block text-[13px] font-semibold leading-snug">{evidence.title}</span>
          <span className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-muted">
            <span className="rounded bg-surface-2 px-1.5 py-0.5 font-medium">
              {SOURCE_LABEL[evidence.source]}
            </span>
            {meta?.year && <span>{meta.year}</span>}
            <span>{evidence.page != null ? `page ${evidence.page}` : "page n/a"}</span>
            <span className="font-mono">{evidence.doc_id}</span>
          </span>
          <span className="mt-2.5 block border-l-2 border-accent/50 pl-2.5 text-foreground/90">
            {clipText(evidence.text, 520)}
          </span>
          {link && (
            <a
              href={link}
              target="_blank"
              rel="noreferrer noopener"
              className="mt-2.5 inline-block font-medium text-accent hover:underline"
            >
              Open paper on arXiv ↗
            </a>
          )}
        </span>
      )}
    </span>
  );
}
