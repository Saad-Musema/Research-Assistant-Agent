"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { ApiError, getHealth, runExperiment, setDirectionStatus } from "@/lib/api";
import { DocsProvider } from "@/lib/docs";
import { fmtMs, fmtTokens } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { planReferences, statusCounts } from "@/lib/plan-model";
import { derivePlanStages, groupTasks, runMetrics } from "@/lib/run-model";
import type { Direction, DirectionStatus, ResearchPlan, Step } from "@/lib/types";
import ActivityFeed from "./ActivityFeed";
import DirectionCard, { type DirectionPatch } from "./DirectionCard";
import ExportMenu from "./ExportMenu";
import StageTracker from "./StageTracker";
import Toast, { useToast } from "./Toast";
import TraceDrawer from "./TraceDrawer";

type Filter = "all" | DirectionStatus;

const FILTERS: { id: Filter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "draft", label: "Draft" },
  { id: "approved", label: "Approved" },
  { id: "rejected", label: "Rejected" },
];

const WORKING_ON: Record<string, string> = {
  gather: "Gathering evidence…",
  propose: "Proposing research directions…",
  novelty: "Checking each direction against prior work…",
  done: "Finishing up…",
};

function PlanSkeleton({ stage }: { stage: string }) {
  return (
    <section aria-label="Plan (in progress)" className="step-in rounded-2xl border border-line bg-surface p-5 md:p-6">
      <div className="mb-5 flex items-center gap-2.5">
        <span className="ring-pulse h-2 w-2 rounded-full bg-accent" />
        <p className="text-sm font-medium">{stage}</p>
      </div>
      <div className="space-y-3" aria-hidden>
        <div className="skeleton h-4 w-8/12" />
        <div className="skeleton h-3.5 w-11/12" />
        <div className="skeleton h-3.5 w-full" />
        <div className="skeleton h-3.5 w-9/12" />
        <div className="skeleton mt-6 h-16 w-full" />
        <div className="skeleton h-3.5 w-10/12" />
        <div className="skeleton h-3.5 w-7/12" />
      </div>
    </section>
  );
}

function StatePill({ state }: { state: "running" | "ready" | "partial" | "error" }) {
  const map = {
    running: { label: "Drafting", cls: "bg-accent/12 text-accent" },
    ready: { label: "Ready for review", cls: "bg-ok/12 text-ok" },
    partial: { label: "Partial", cls: "bg-warn/12 text-warn" },
    error: { label: "Failed", cls: "bg-bad/12 text-bad" },
  }[state];
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${map.cls}`}>
      <span className={`h-1.5 w-1.5 rounded-full bg-current ${state === "running" ? "pulse-dot" : ""}`} />
      {map.label}
    </span>
  );
}

function applyPatch(plan: ResearchPlan, id: string, f: (d: Direction) => Direction): ResearchPlan {
  return { ...plan, directions: plan.directions.map((d) => (d.id === id ? f(d) : d)) };
}

export default function PlanView({
  goal,
  steps,
  plan: planProp,
  live,
  elapsedMs,
  error,
  meta,
  actions,
  canExport = true,
}: {
  goal: string;
  steps: Step[];
  plan: ResearchPlan | null;
  live: boolean;
  elapsedMs?: number;
  error?: string | null;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
  canExport?: boolean;
}) {
  const [trace, setTrace] = useState(false);
  const [filter, setFilter] = useState<Filter>("all");
  const [edit, setEdit] = useState<{ base: ResearchPlan; value: ResearchPlan } | null>(null);
  const [pending, setPending] = useState<ReadonlySet<string>>(new Set());
  const [starting, setStarting] = useState<string | null>(null);
  const toast = useToast();
  const router = useRouter();
  const health = useFetch(getHealth, String(live));

  const view = useMemo(() => groupTasks(steps), [steps]);
  const progress = useMemo(() => derivePlanStages(steps, live), [steps, live]);
  const m = useMemo(() => runMetrics(steps), [steps]);

  const plan = edit && edit.base === planProp ? edit.value : planProp;
  const refs = useMemo(() => (plan ? planReferences(plan) : new Map<string, number>()), [plan]);
  const evidence = useMemo(() => new Map((plan?.evidence ?? []).map((e) => [e.eid, e])), [plan]);
  const counts = useMemo(() => statusCounts(plan?.directions ?? []), [plan]);
  const stageLabel = WORKING_ON[progress.current ?? "gather"];

  async function change(d: Direction, patch: DirectionPatch) {
    if (!planProp || !plan) return;
    const base = planProp;
    const before = { status: d.status, note: d.note };
    const status = patch.status ?? d.status;
    const next = (cur: ResearchPlan) =>
      applyPatch(cur, d.id, (x) => ({
        ...x,
        status,
        note: patch.note !== undefined ? patch.note || null : x.note,
      }));
    setEdit((cur) => ({ base, value: next(cur && cur.base === base ? cur.value : base) }));
    setPending((p) => new Set(p).add(d.id));
    try {
      await setDirectionStatus(base.plan_id, d.id, status, patch.note);
    } catch (e) {
      // Only roll back the fields this request touched.
      setEdit((cur) => ({
        base,
        value: applyPatch(cur && cur.base === base ? cur.value : base, d.id, (x) => ({
          ...x,
          ...(patch.status !== undefined ? { status: before.status } : {}),
          ...(patch.note !== undefined ? { note: before.note } : {}),
        })),
      }));
      toast.show(e instanceof Error ? `Could not save: ${e.message}` : "Could not save the change");
    } finally {
      setPending((p) => {
        const n = new Set(p);
        n.delete(d.id);
        return n;
      });
    }
  }

  const h = health.data;
  const blocked =
    h?.experiments_ready === false
      ? "The experiment environment is not set up. Run ra experiments-setup first."
      : h?.active_run_id
        ? "Another run is in progress. Try again when it finishes."
        : null;

  async function startExperiment(d: Direction) {
    if (!plan) return;
    setStarting(d.id);
    try {
      const { run_id, experiment_id } = await runExperiment(plan.plan_id, d.id);
      router.push(`/experiments/${encodeURIComponent(experiment_id)}?run=${encodeURIComponent(run_id)}`);
    } catch (e) {
      toast.show(
        e instanceof ApiError && e.status === 409
          ? "Another run is in progress. Try again when it finishes."
          : e instanceof Error
            ? e.message
            : "Could not start the experiment",
      );
      setStarting(null);
      health.reload();
    }
  }

  const status = plan
    ? plan.degraded_reason
      ? "partial"
      : "ready"
    : error
      ? "error"
      : live
        ? "running"
        : null;
  const shown = plan ? plan.directions.filter((d) => filter === "all" || d.status === filter) : [];
  const hasFeed = steps.length > 0 || live;

  return (
    <DocsProvider>
      <div className="space-y-5">
        <header className="flex flex-wrap items-start gap-x-6 gap-y-3">
          <div className="min-w-0 flex-1 basis-[420px]">
            {meta}
            <h1 className="text-balance text-[22px] font-semibold leading-snug tracking-tight md:text-2xl">{goal}</h1>
            <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[13px] text-muted">
              {status && <StatePill state={status} />}
              {plan && (
                <>
                  <span className="tabular-nums">
                    {counts.all} direction{counts.all === 1 ? "" : "s"}
                  </span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{counts.approved} approved</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{counts.rejected} rejected</span>
                </>
              )}
              {steps.length > 0 && (
                <>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{fmtMs(elapsedMs ?? m.elapsedMs)}</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{m.llmCalls} LLM calls</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{fmtTokens(m.tokens)} tokens</span>
                </>
              )}
            </div>
            {plan && plan.source_run_ids.length > 0 && (
              <p className="mt-2 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-xs text-muted">
                Built from
                {plan.source_run_ids.map((id) => (
                  <Link
                    key={id}
                    href={`/runs/${encodeURIComponent(id)}`}
                    className="rounded bg-surface-2 px-1.5 py-0.5 font-mono hover:text-foreground"
                  >
                    {id}
                  </Link>
                ))}
              </p>
            )}
          </div>
          <div className="flex items-center gap-2 print:hidden">
            {actions}
            {plan && canExport && !live && <ExportMenu planId={plan.plan_id} />}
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

        {hasFeed && (
          <div className="print:hidden">
            <StageTracker progress={progress} />
          </div>
        )}

        {error && (
          <p role="alert" className="rounded-xl border border-bad/30 bg-bad/10 px-4 py-3 text-sm text-bad">
            Planning failed: {error}
          </p>
        )}
        {plan?.degraded_reason && (
          <p role="status" className="rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-sm text-warn">
            This plan is partial: {plan.degraded_reason}.
          </p>
        )}

        <div className={hasFeed ? "grid gap-8 desk:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]" : "max-w-4xl"}>
          <div className="min-w-0 space-y-4">
            {plan ? (
              <>
                <div role="group" aria-label="Filter directions" className="flex flex-wrap items-center gap-1.5 print:hidden">
                  {FILTERS.map((f) => {
                    const on = filter === f.id;
                    return (
                      <button
                        key={f.id}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setFilter(f.id)}
                        className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[13px] font-medium transition-colors ${
                          on
                            ? "border-accent/50 bg-accent/12 text-accent"
                            : "border-line bg-surface text-muted hover:bg-surface-2 hover:text-foreground"
                        }`}
                      >
                        {f.label}
                        <span className="tabular-nums opacity-70">{counts[f.id]}</span>
                      </button>
                    );
                  })}
                </div>
                {plan.directions.length === 0 && (
                  <p className="rounded-2xl border border-dashed border-line-strong p-8 text-center text-sm text-muted">
                    The crew found no directions it could ground in the evidence.
                  </p>
                )}
                {plan.directions.length > 0 && shown.length === 0 && (
                  <p className="rounded-2xl border border-dashed border-line-strong p-8 text-center text-sm text-muted">
                    No {filter} directions.
                  </p>
                )}
                <div className="space-y-4">
                  {shown.map((d) => (
                    <DirectionCard
                      key={d.id}
                      direction={d}
                      index={plan.directions.indexOf(d)}
                      refs={refs}
                      evidence={evidence}
                      evidenceList={plan.evidence}
                      pending={pending.has(d.id)}
                      onChange={(patch) => void change(d, patch)}
                      runState={{ blocked: live ? "The plan is still being drafted." : blocked, starting: starting === d.id }}
                      onRunExperiment={() => void startExperiment(d)}
                    />
                  ))}
                </div>
              </>
            ) : live ? (
              <PlanSkeleton stage={stageLabel} />
            ) : (
              <p className="rounded-2xl border border-dashed border-line-strong p-8 text-center text-sm text-muted">
                This run produced no plan{error ? "." : " (it may have failed)."}
              </p>
            )}
          </div>
          {hasFeed && (
            <div className="desk:sticky desk:top-[4.5rem] desk:self-start print:hidden">
              <ActivityFeed tasks={view.tasks} live={live} />
            </div>
          )}
        </div>
      </div>
      {trace && <TraceDrawer steps={steps} onClose={() => setTrace(false)} />}
      <Toast message={toast.message} onDismiss={toast.dismiss} />
    </DocsProvider>
  );
}
