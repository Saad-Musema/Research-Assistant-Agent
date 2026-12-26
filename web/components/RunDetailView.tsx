"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ExperimentView } from "@/components/ExperimentPanel";
import PlanView from "@/components/PlanView";
import RunView from "@/components/RunView";
import { getPlan, getRun, replayGapMs } from "@/lib/api";
import { fmtDate } from "@/lib/format";
import { useFetch, useRunStream } from "@/lib/hooks";
import type { ResearchPlan } from "@/lib/types";

export default function RunDetailView({ runId }: { runId: string }) {
  const { data, error, loading, reload } = useFetch(() => getRun(runId), runId);
  const stream = useRunStream();
  const running = data?.running === true;
  const { start } = stream;

  // An in-progress run has no file yet: follow it over SSE, then reload the saved one.
  useEffect(() => {
    if (running) start(runId);
  }, [running, runId, start]);
  useEffect(() => {
    if (running && (stream.phase === "done" || stream.phase === "error")) reload();
  }, [running, stream.phase, reload]);

  // null = show everything; a number = how many steps a replay has revealed
  const [shown, setShown] = useState<number | null>(null);
  // /runs/<id>?replay=1 opens straight into a replay (handy for demos).
  const autoReplayed = useRef(false);
  useEffect(() => {
    if (autoReplayed.current || !data || data.running) return;
    autoReplayed.current = true;
    if (new URLSearchParams(window.location.search).get("replay") !== "1") return;
    const id = setTimeout(() => setShown(0), 0);
    return () => clearTimeout(id);
  }, [data]);
  const steps = data?.run.steps;
  const total = steps?.length ?? 0;

  useEffect(() => {
    if (shown === null || !steps) return;
    if (shown >= total) {
      const id = setTimeout(() => setShown(null), 600);
      return () => clearTimeout(id);
    }
    const wait = shown === 0 ? 350 : replayGapMs(steps[shown - 1], steps[shown]);
    const id = setTimeout(() => setShown(shown + 1), wait);
    return () => clearTimeout(id);
  }, [shown, total, steps]);

  // A plan run's final step holds the plan as drafted; later edits live in the store.
  const finalOut = steps?.find((s) => s.kind === "final")?.output;
  const planId = finalOut && "plan_id" in finalOut && "directions" in finalOut ? finalOut.plan_id : null;
  const [stored, setStored] = useState<{ id: string; plan: ResearchPlan | null } | null>(null);
  useEffect(() => {
    if (!planId) return;
    let cancelled = false;
    getPlan(planId).then(
      (plan) => !cancelled && setStored({ id: planId, plan }),
      () => !cancelled && setStored({ id: planId, plan: null }),
    );
    return () => {
      cancelled = true;
    };
  }, [planId]);

  if (loading) return <p className="text-sm text-muted">Loading...</p>;
  if (error || !data) {
    return (
      <div className="space-y-2">
        <p role="alert" className="text-sm text-bad">
          {error?.message ?? "Run not found"}
        </p>
        <Link href="/runs" className="text-sm text-accent hover:underline">
          Back to runs
        </Link>
      </div>
    );
  }

  const { run } = data;
  // An experiment run keeps its record on the final step.
  const expStep = run.steps.find((s) => s.kind === "final" && "experiment_id" in s.output);
  const rec = expStep && expStep.kind === "final" && "experiment_id" in expStep.output ? expStep.output : null;
  if (rec || run.steps.some((s) => s.agent === "experimenter")) {
    return (
      <ExperimentView
        title={run.question}
        record={running ? stream.experiment : rec}
        steps={running && stream.steps.length ? stream.steps : run.steps}
        live={running}
        elapsedMs={running ? stream.elapsedMs : undefined}
        error={running ? stream.error : null}
        meta={
          <div className="mb-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
            <Link href="/runs" className="hover:text-foreground">
              &larr; All runs
            </Link>
            <span aria-hidden>·</span>
            <span>{fmtDate(run.created_at)}</span>
            <span aria-hidden>·</span>
            <span className="font-mono">{run.run_id}</span>
            {rec && (
              <>
                <span aria-hidden>·</span>
                <Link href={`/experiments/${encodeURIComponent(rec.experiment_id)}`} className="hover:text-foreground">
                  Open the experiment
                </Link>
              </>
            )}
          </div>
        }
      />
    );
  }
  // A plan run keeps its plan on the final step.
  const planStep = run.steps.find((s) => s.kind === "final" && "directions" in s.output);
  if (planStep && planStep.kind === "final" && "directions" in planStep.output) {
    if (planId && stored?.id !== planId) return <p className="text-sm text-muted">Loading...</p>;
    return (
      <PlanView
        goal={run.question}
        steps={run.steps}
        plan={(stored?.id === planId && stored.plan) || planStep.output}
        live={false}
        meta={
          <div className="mb-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
            <Link href="/runs" className="hover:text-foreground">
              &larr; All runs
            </Link>
            <span aria-hidden>·</span>
            <span>{fmtDate(run.created_at)}</span>
            <span aria-hidden>·</span>
            <span className="font-mono">{run.run_id}</span>
          </div>
        }
      />
    );
  }
  const replaying = shown !== null;
  const liveSteps = stream.steps.length ? stream.steps : run.steps;
  const visible = running ? liveSteps : replaying ? run.steps.slice(0, shown) : run.steps;

  return (
    <RunView
      question={run.question}
      steps={visible}
      brief={running ? stream.brief : replaying ? null : data.brief}
      live={replaying || running}
      exportRunId={run.run_id}
      elapsedMs={running ? stream.elapsedMs : undefined}
      error={running ? stream.error : null}
      meta={
        <div className="mb-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
          <Link href="/runs" className="hover:text-foreground">
            &larr; All runs
          </Link>
          <span aria-hidden>·</span>
          <span>{fmtDate(run.created_at)}</span>
          <span aria-hidden>·</span>
          <span className="font-mono">{run.run_id}</span>
        </div>
      }
      actions={
        <button
          type="button"
          onClick={() => setShown(0)}
          disabled={replaying || running}
          className="rounded-lg bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-fg transition-opacity hover:opacity-90 disabled:opacity-40"
        >
          {running ? "Running..." : replaying ? "Replaying..." : "▶ Replay"}
        </button>
      }
    />
  );
}
