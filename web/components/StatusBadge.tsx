"use client";

import { useId, useState } from "react";

export type BadgeStatus = "supported" | "partial" | "refused" | "running" | "error";

const STYLE: Record<BadgeStatus, string> = {
  supported: "bg-ok/12 text-ok",
  partial: "bg-warn/12 text-warn",
  refused: "bg-off/15 text-off",
  running: "bg-accent/12 text-accent",
  error: "bg-bad/12 text-bad",
};

const EXPLAIN: Record<BadgeStatus, string> = {
  supported: "Every claim was checked against its cited passage.",
  partial: "Some claims could not be backed by the evidence and were flagged.",
  refused: "The library does not hold enough evidence, so the crew declined to answer.",
  running: "The crew is still working on this question.",
  error: "The run stopped on an error.",
};

export default function StatusBadge({
  status,
  explain = false,
}: {
  status: BadgeStatus | string | null;
  explain?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const id = useId();
  if (!status) return <span className="text-muted">-</span>;
  const key = (status in STYLE ? status : "refused") as BadgeStatus;
  const pill = (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${STYLE[key]}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full bg-current ${key === "running" ? "pulse-dot" : ""}`} />
      {status}
    </span>
  );
  if (!explain) return pill;
  return (
    <span className="relative inline-block">
      <button
        type="button"
        aria-describedby={open ? id : undefined}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((o) => !o)}
        className="rounded-full"
      >
        {pill}
      </button>
      {open && (
        <span
          id={id}
          role="tooltip"
          className="step-in absolute left-0 top-full z-30 mt-2 w-64 rounded-lg border border-line bg-surface p-2.5 text-xs leading-relaxed text-foreground shadow-lg"
        >
          {EXPLAIN[key]}
        </span>
      )}
    </span>
  );
}
