"use client";

import { useId, useRef, useState } from "react";
import type { Evidence } from "@/lib/types";

const SOURCE_LABEL = { library: "Library", arxiv: "arXiv" } as const;

export default function CitationChip({
  eid,
  evidence,
}: {
  eid: string;
  evidence?: Evidence;
}) {
  const [open, setOpen] = useState(false);
  const [alignRight, setAlignRight] = useState(false);
  const pinned = useRef(false);
  const ref = useRef<HTMLSpanElement>(null);
  const cardId = useId();

  if (!evidence) {
    return (
      <span
        title="No matching evidence"
        className="mx-0.5 inline-block rounded border border-dashed border-line px-1.5 text-xs text-muted"
      >
        {eid}
      </span>
    );
  }

  const show = () => {
    const r = ref.current?.getBoundingClientRect();
    if (r) setAlignRight(r.left + 400 > window.innerWidth);
    setOpen(true);
  };
  const hide = () => {
    if (!pinned.current) setOpen(false);
  };

  return (
    <span
      ref={ref}
      className="relative ml-0.5 inline-block align-baseline"
      onMouseEnter={show}
      onMouseLeave={hide}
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
        onFocus={show}
        onClick={() => {
          pinned.current = !pinned.current;
          if (pinned.current) show();
          else setOpen(false);
        }}
        className="rounded bg-accent/12 px-1.5 text-xs font-medium text-accent transition-colors hover:bg-accent/25"
      >
        {eid}
      </button>
      {open && (
        <span
          id={cardId}
          role="tooltip"
          className={`absolute top-full z-30 mt-1 block w-96 max-w-[80vw] rounded-lg border border-line bg-surface p-3 text-left text-xs font-normal leading-relaxed text-foreground shadow-xl ${
            alignRight ? "right-0" : "left-0"
          }`}
        >
          <span className="block text-sm font-semibold leading-snug">
            {evidence.title}
          </span>
          <span className="mt-1 flex items-center gap-2 text-muted">
            <span className="rounded bg-surface-2 px-1.5 py-0.5">
              {SOURCE_LABEL[evidence.source]}
            </span>
            <span>{evidence.page != null ? `p. ${evidence.page}` : "page n/a"}</span>
            <span className="font-mono">{evidence.doc_id}</span>
          </span>
          <span className="mt-2 block border-l-2 border-accent/40 pl-2 text-foreground/90">
            {evidence.text}
          </span>
        </span>
      )}
    </span>
  );
}
