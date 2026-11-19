"use client";

import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { ApiError, planGoal } from "@/lib/api";
import { DocsProvider } from "@/lib/docs";
import { fmtMs, fmtTokens } from "@/lib/format";
import { deriveStages, groupTasks, runMetrics } from "@/lib/run-model";
import type { Brief, Step } from "@/lib/types";
import ActivityFeed from "./ActivityFeed";
import BriefPanel, { BriefSkeleton } from "./BriefPanel";
import ExportMenu from "./ExportMenu";
import StageTracker from "./StageTracker";
import StatusBadge from "./StatusBadge";
import Toast, { useToast } from "./Toast";
import TraceDrawer from "./TraceDrawer";

const WORKING_ON: Record<string, string> = {
  plan: "Planning the work…",
  gather: "Gathering evidence…",
  compare: "Comparing the papers…",
  write: "Writing the brief…",
  check: "Checking every claim…",
  done: "Finishing up…",
};

function PlanFromBrief({ runId, question, onError }: { runId: string; question: string; onError: (m: string) => void }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  async function go() {
    setBusy(true);
    const goal = `Propose research directions that follow from: ${question}`;
    try {
      const { run_id } = await planGoal(goal, true, [runId]);
      router.push(`/?stream=${encodeURIComponent(run_id)}&goal=${encodeURIComponent(goal)}`);
    } catch (e) {
      onError(
        e instanceof ApiError && e.status === 409
          ? "Another run is in progress. Try again when it finishes."
          : e instanceof Error
            ? e.message
            : "Could not start the plan",
      );
      setBusy(false);
    }
  }
  return (
    <button
      type="button"
      onClick={go}
      disabled={busy}
      className="rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium transition-colors hover:bg-surface-2 disabled:opacity-40"
    >
      {busy ? "Starting…" : "Draft a research plan"}
    </button>
  );
}

export default function RunView({
  question,
  steps,
  brief: briefProp,
  live,
  elapsedMs,
  error,
  meta,
  actions,
  exportRunId,
}: {
  question: string;
  steps: Step[];
  brief?: Brief | null;
  live: boolean;
  /** Overrides the span derived from step timestamps (live wall clock). */
  elapsedMs?: number;
  error?: string | null;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
  /** Shows the Export menu for this saved run. */
  exportRunId?: string;
}) {
  const [trace, setTrace] = useState(false);
  const toast = useToast();
  const view = useMemo(() => groupTasks(steps), [steps]);
  const progress = useMemo(() => deriveStages(steps, live), [steps, live]);
  const m = useMemo(() => runMetrics(steps), [steps]);
  const brief = briefProp ?? view.brief;
  const status = brief ? brief.status : error ? "error" : live ? "running" : null;
  const stageLabel = WORKING_ON[progress.current ?? "plan"];

  return (
    <DocsProvider>
      <div className="space-y-5">
        <header className="flex flex-wrap items-start gap-x-6 gap-y-3">
          <div className="min-w-0 flex-1 basis-[420px]">
            {meta}
            <h1 className="text-balance text-[22px] font-semibold leading-snug tracking-tight md:text-2xl">
              {question}
            </h1>
            <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[13px] text-muted">
              {status && <StatusBadge status={status} explain />}
              <span className="tabular-nums">{fmtMs(elapsedMs ?? m.elapsedMs)}</span>
              <span aria-hidden>·</span>
              <span className="tabular-nums">{m.llmCalls} LLM calls</span>
              <span aria-hidden>·</span>
              <span className="tabular-nums">{fmtTokens(m.tokens)} tokens</span>
              <span aria-hidden>·</span>
              <span className="tabular-nums">{m.cachedPct}% cached</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {actions}
            {exportRunId && brief && !live && brief.citations.length > 0 && (
              <PlanFromBrief
                runId={exportRunId}
                question={question}
                onError={toast.show}
              />
            )}
            {exportRunId && brief && !live && <ExportMenu runId={exportRunId} />}
            <button
              type="button"
              onClick={() => setTrace(true)}
              disabled={steps.length === 0}
              className="rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium transition-colors hover:bg-surface-2 disabled:opacity-40"
            >
              Developer view
            </button>
          </div>
        </header>

        <StageTracker progress={progress} />

        {error && (
          <p role="alert" className="rounded-xl border border-bad/30 bg-bad/10 px-4 py-3 text-sm text-bad">
            Run failed: {error}
          </p>
        )}

        <div className="grid gap-8 desk:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]">
          <div className="min-w-0 space-y-4">
            {brief ? (
              <BriefPanel brief={brief} critique={view.critique} />
            ) : live ? (
              <BriefSkeleton stage={stageLabel} />
            ) : (
              <p className="rounded-2xl border border-dashed border-line-strong p-8 text-center text-sm text-muted">
                This run has no brief{error ? "." : " (it may have failed)."}
              </p>
            )}
          </div>
          <div className="desk:sticky desk:top-[4.5rem] desk:self-start">
            <ActivityFeed tasks={view.tasks} live={live} />
          </div>
        </div>
      </div>
      {trace && <TraceDrawer steps={steps} onClose={() => setTrace(false)} />}
      <Toast message={toast.message} onDismiss={toast.dismiss} />
    </DocsProvider>
  );
}
