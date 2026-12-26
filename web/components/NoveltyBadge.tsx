"use client";

import { useId, useState } from "react";
import type { NoveltyTone, NoveltyView } from "@/lib/plan-model";
import { paperKey } from "@/lib/references";
import type { Evidence } from "@/lib/types";
import CitationChip from "./CitationChip";

const TONE: Record<NoveltyTone, { pill: string; bar: string }> = {
  bad: { pill: "bg-bad/12 text-bad", bar: "border-bad/40" },
  warn: { pill: "bg-warn/12 text-warn", bar: "border-warn/40" },
  ok: { pill: "bg-ok/12 text-ok", bar: "border-ok/40" },
  neutral: { pill: "bg-off/15 text-off", bar: "border-line-strong" },
};

function Mark({ tone }: { tone: NoveltyTone }) {
  const common = { width: 12, height: 12, viewBox: "0 0 12 12", fill: "none", "aria-hidden": true } as const;
  const stroke = { stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round" } as const;
  if (tone === "ok")
    return (
      <svg {...common}>
        <path d="M2.5 6.3l2.3 2.3 4.7-5" {...stroke} />
      </svg>
    );
  if (tone === "bad")
    return (
      <svg {...common}>
        <path d="M3 3l6 6M9 3l-6 6" {...stroke} />
      </svg>
    );
  if (tone === "warn")
    return (
      <svg {...common}>
        <path d="M2.5 6h7M6.5 3l3 3-3 3" {...stroke} />
      </svg>
    );
  return (
    <svg {...common}>
      <circle cx="6" cy="6" r="4" {...stroke} />
      <path d="M6 5.5v2.2M6 4v.1" {...stroke} />
    </svg>
  );
}

export default function NoveltyBadge({
  view,
  refs,
  evidence,
}: {
  view: NoveltyView;
  refs: Map<string, number>;
  evidence: Map<string, Evidence>;
}) {
  const [open, setOpen] = useState(false);
  const panel = useId();
  const tone = TONE[view.tone];
  const n = view.prior.length;
  const hasDetail = n > 0 || view.reason.length > 0;

  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-start gap-x-3 gap-y-1.5">
        <span
          className={`inline-flex max-w-full items-start gap-1.5 rounded-xl px-2.5 py-1 text-[13px] font-medium leading-snug ${tone.pill}`}
        >
          <span className="mt-[3px] shrink-0">
            <Mark tone={view.tone} />
          </span>
          <span className="min-w-0">{view.label}</span>
        </span>
        {hasDetail && (
          <button
            type="button"
            aria-expanded={open}
            aria-controls={panel}
            onClick={() => setOpen((o) => !o)}
            className="inline-flex items-center gap-1 py-1 text-xs font-medium text-muted hover:text-foreground"
          >
            <span aria-hidden className={`inline-block transition-transform ${open ? "rotate-90" : ""}`}>
              ▸
            </span>
            {open ? "Hide" : n > 0 ? `Prior work (${n})` : "Why"}
          </button>
        )}
      </div>

      {open && (
        <div id={panel} className={`step-in mt-2 space-y-3 border-l-2 pl-3.5 ${tone.bar}`}>
          {view.reason && <p className="text-[13px] leading-relaxed text-foreground/90">{view.reason}</p>}
          {n > 0 && (
            <ul className="space-y-2.5">
              {view.prior.map((p, i) => {
                const num = refs.get(paperKey(p.doc_id));
                return (
                  <li key={`${p.doc_id}-${i}`} className="text-[13px] leading-relaxed">
                    <p className="font-medium leading-snug">
                      {num != null && <span className="mr-1.5 tabular-nums text-muted">[{num}]</span>}
                      {p.title}
                    </p>
                    <p className="mt-0.5 text-muted">{p.how_it_differs}</p>
                    {p.eids.length > 0 && (
                      <p className="mt-1.5">
                        {p.eids.map((e) => (
                          <CitationChip key={e} eid={e} evidence={evidence.get(e)} />
                        ))}
                      </p>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
