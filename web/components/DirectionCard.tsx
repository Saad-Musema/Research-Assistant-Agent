"use client";

import Link from "next/link";
import { useId, useRef, useState } from "react";
import { verdictView } from "@/lib/experiment-model";
import { noveltyView } from "@/lib/plan-model";
import type { Direction, DirectionStatus, Evidence } from "@/lib/types";
import CitationChip from "./CitationChip";
import NoveltyBadge from "./NoveltyBadge";
import VerdictBadge from "./VerdictBadge";

export interface DirectionPatch {
  status?: DirectionStatus;
  note?: string;
}

export interface ExperimentRunState {
  /** Why running is unavailable right now; null when it can be started. */
  blocked: string | null;
  starting: boolean;
}

const STATUS_PILL: Record<DirectionStatus, { label: string; cls: string }> = {
  draft: { label: "Draft", cls: "bg-off/15 text-off" },
  approved: { label: "Approved", cls: "bg-ok/12 text-ok" },
  rejected: { label: "Rejected", cls: "bg-bad/12 text-bad" },
};

const FRAME: Record<DirectionStatus, string> = {
  draft: "border-line",
  approved: "border-ok/45",
  rejected: "border-line",
};

function Label({ children }: { children: React.ReactNode }) {
  return <h4 className="eyebrow mb-1.5">{children}</h4>;
}

function Block({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <Label>{label}</Label>
      <p className="text-[14px] leading-relaxed">{children}</p>
    </div>
  );
}

function Column({ label, items }: { label: string; items: string[] }) {
  return (
    <div className="min-w-0 p-3.5">
      <Label>{label}</Label>
      {items.length === 0 ? (
        <p className="text-[13px] text-muted">None listed</p>
      ) : (
        <ul className="space-y-1.5 text-[13px] leading-snug">
          {items.map((it, i) => (
            <li key={i} className="flex gap-2">
              <span aria-hidden className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-muted" />
              <span className="min-w-0">{it}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function DirectionCard({
  direction: d,
  index,
  refs,
  evidence,
  evidenceList,
  pending,
  onChange,
  runState,
  onRunExperiment,
}: {
  direction: Direction;
  index: number;
  refs: Map<string, number>;
  evidence: Map<string, Evidence>;
  evidenceList: Evidence[];
  pending: boolean;
  onChange: (patch: DirectionPatch) => void;
  runState?: ExperimentRunState;
  onRunExperiment?: () => void;
}) {
  const tipId = useId();
  const [expanded, setExpanded] = useState<boolean | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const rejected = d.status === "rejected";
  const open = expanded ?? !rejected;
  const note = draft ?? d.note ?? "";
  const novelty = noveltyView(d, refs, evidenceList);
  const pill = STATUS_PILL[d.status];

  const toggle = (next: Exclude<DirectionStatus, "draft">) => {
    onChange({ status: d.status === next ? "draft" : next });
    setExpanded(null);
  };
  const cancelled = useRef(false);
  const commitNote = () => {
    if (cancelled.current) {
      cancelled.current = false;
      setDraft(null);
      return;
    }
    if (draft !== null && draft.trim() !== (d.note ?? "")) onChange({ note: draft.trim() });
    setDraft(null);
  };

  return (
    <article
      aria-label={`Direction ${index + 1}: ${d.title}`}
      data-status={d.status}
      className={`step-in relative overflow-hidden rounded-2xl border bg-surface transition-colors ${FRAME[d.status]}`}
    >
      {d.status !== "draft" && (
        <span
          aria-hidden
          className={`absolute inset-y-0 left-0 w-1 ${d.status === "approved" ? "bg-ok" : "bg-bad/70"}`}
        />
      )}

      <div className="p-5 md:p-6">
        <header className="flex items-start gap-3">
          <span className="mt-0.5 shrink-0 rounded-md bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-muted">
            D{index + 1}
          </span>
          <h3
            className={`min-w-0 flex-1 text-balance text-[17px] font-semibold leading-snug tracking-tight ${
              rejected ? "text-muted" : ""
            }`}
          >
            {d.title}
          </h3>
          <span
            className={`inline-flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${pill.cls}`}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-current" />
            {pill.label}
          </span>
        </header>

        {novelty && (
          <div className="mt-3">
            <NoveltyBadge view={novelty} refs={refs} evidence={evidence} />
          </div>
        )}

        <p className={`mt-3 text-[14px] leading-relaxed ${rejected ? "text-muted" : "text-foreground/90"}`}>
          {d.summary}
        </p>

        {rejected && (
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setExpanded(!open)}
            className="mt-2 text-xs font-medium text-muted hover:text-foreground"
          >
            {open ? "Hide details" : "Show details"}
          </button>
        )}

        {open && (
          <div className={`mt-5 space-y-5 ${rejected ? "opacity-75" : ""}`}>
            <div className="rounded-xl border-l-2 border-accent/60 bg-accent/[0.06] px-4 py-3">
              <Label>Hypothesis</Label>
              <p className="text-[14px] leading-relaxed">{d.hypothesis}</p>
            </div>

            <div className="grid gap-5 md:grid-cols-2">
              <Block label="Falsifying experiment">{d.falsifying_experiment}</Block>
              <Block label="Smallest experiment">{d.smallest_experiment}</Block>
            </div>

            <div className="grid grid-cols-2 overflow-hidden rounded-xl border border-line md:grid-cols-4 md:divide-x md:divide-line max-md:[&>*:nth-child(even)]:border-l max-md:[&>*:nth-child(n+3)]:border-t max-md:[&>*]:border-line">
              <Column label="Baselines" items={d.baselines} />
              <Column label="Metrics" items={d.metrics} />
              <Column label="Ablations" items={d.ablations} />
              <Column label="Confounds" items={d.confounds} />
            </div>

            {d.eids.length > 0 && (
              <p className="flex flex-wrap items-center gap-x-1 gap-y-1 text-xs text-muted">
                <span className="mr-1">Grounded in</span>
                {d.eids.map((e) => (
                  <CitationChip key={e} eid={e} evidence={evidence.get(e)} />
                ))}
              </p>
            )}
          </div>
        )}

        {d.experiment_id && (
          <div className="mt-5 flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border border-line bg-surface-2/60 px-3.5 py-2.5">
            <h4 className="eyebrow">Experiment</h4>
            {d.experiment_verdict ? (
              <VerdictBadge
                view={verdictView(
                  d.experiment_verdict === "invalid" || d.experiment_verdict === "failed"
                    ? { status: d.experiment_verdict, verdict: null, reason: null }
                    : { status: "done", verdict: d.experiment_verdict, reason: null },
                )}
                compact
              />
            ) : (
              <span className="text-xs text-muted">No verdict</span>
            )}
            <Link
              href={`/experiments/${encodeURIComponent(d.experiment_id)}`}
              className="ml-auto text-[13px] font-medium text-accent hover:underline"
            >
              {d.experiment_verdict ? "See the numbers" : "See why"} <span aria-hidden>&rarr;</span>
            </Link>
          </div>
        )}

        <footer className="mt-5 flex flex-wrap items-center gap-2 border-t border-line pt-4 print:hidden">
          <button
            type="button"
            aria-pressed={d.status === "approved"}
            onClick={() => toggle("approved")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors ${
              d.status === "approved"
                ? "border-ok bg-ok text-accent-fg"
                : "border-ok/40 text-ok hover:bg-ok/10"
            }`}
          >
            <span aria-hidden>✓</span>
            {d.status === "approved" ? "Approved" : "Approve"}
          </button>
          <button
            type="button"
            aria-pressed={rejected}
            onClick={() => toggle("rejected")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors ${
              rejected ? "border-bad bg-bad text-accent-fg" : "border-bad/40 text-bad hover:bg-bad/10"
            }`}
          >
            <span aria-hidden>✗</span>
            {rejected ? "Rejected" : "Reject"}
          </button>
          {d.status === "approved" && runState && onRunExperiment && (
            <span className="group relative inline-flex">
              <button
                type="button"
                aria-disabled={runState.blocked !== null || runState.starting}
                aria-describedby={runState.blocked ? tipId : undefined}
                onClick={() => {
                  if (!runState.blocked && !runState.starting) onRunExperiment();
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors ${
                  runState.blocked || runState.starting
                    ? "cursor-not-allowed border-line text-muted opacity-60"
                    : "border-accent/50 text-accent hover:bg-accent/10"
                }`}
              >
                <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden>
                  <path
                    d="M5.5 1.8h3M6 1.8v4L2.6 11.2a.9.9 0 00.8 1.3h7.2a.9.9 0 00.8-1.3L8 5.8v-4"
                    stroke="currentColor"
                    strokeWidth="1.3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                {runState.starting ? "Starting…" : d.experiment_id ? "Run again" : "Run experiment"}
              </button>
              {runState.blocked && (
                <span
                  id={tipId}
                  role="tooltip"
                  className="pointer-events-none absolute bottom-full left-0 z-30 mb-2 hidden w-64 rounded-lg border border-line bg-surface p-2.5 text-xs leading-relaxed text-foreground shadow-lg group-focus-within:block group-hover:block"
                >
                  {runState.blocked}
                </span>
              )}
            </span>
          )}
          <label className="sr-only" htmlFor={`note-${d.id}`}>
            Note for {d.title}
          </label>
          <input
            id={`note-${d.id}`}
            type="text"
            maxLength={2000}
            value={note}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commitNote}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
              if (e.key === "Escape") {
                cancelled.current = true;
                e.currentTarget.blur();
              }
            }}
            placeholder="Add a note…"
            className="min-w-[10rem] flex-1 rounded-lg border border-line bg-background px-3 py-1.5 text-sm placeholder:text-muted focus:border-accent/60 focus:outline-none"
          />
          <span role="status" className="w-14 text-xs text-muted">
            {pending ? "Saving…" : ""}
          </span>
        </footer>
      </div>
    </article>
  );
}
