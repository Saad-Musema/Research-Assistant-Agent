"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, use, useEffect } from "react";
import { ExperimentView } from "@/components/ExperimentPanel";
import { getExperiment, getPlan, getRun } from "@/lib/api";
import { isFinished } from "@/lib/experiment-model";
import { fmtDate } from "@/lib/format";
import { useFetch, useRunStream } from "@/lib/hooks";
import type { ExperimentDetail } from "@/lib/types";

// /experiments/<id>?run=<run_id> follows a run that was just started; the record may not be saved yet.
function ExperimentPage({ id }: { id: string }) {
  const runParam = useSearchParams().get("run");
  const detail = useFetch(() => getExperiment(id), id);
  const stream = useRunStream();
  const { start } = stream;
  const saved = detail.data;

  const followId = runParam ?? (saved && !isFinished(saved.status) ? saved.run_id : null);
  useEffect(() => {
    if (followId) start(followId);
  }, [followId, start]);

  const { reload } = detail;
  useEffect(() => {
    if (followId && (stream.phase === "done" || stream.phase === "error")) reload();
  }, [followId, stream.phase, reload]);

  const runId = saved?.run_id ?? stream.experiment?.run_id ?? "";
  const savedSteps = useFetch(async () => {
    if (!runId) return [];
    try {
      return (await getRun(runId)).run.steps;
    } catch {
      return [];
    }
  }, runId);
  const planId = saved?.plan_id ?? stream.experiment?.plan_id ?? "";
  const plan = useFetch(async () => {
    if (!planId) return null;
    try {
      return await getPlan(planId);
    } catch {
      return null;
    }
  }, planId);

  const streaming = stream.phase !== "idle";
  const steps = streaming ? stream.steps : (savedSteps.data ?? []);
  const live = stream.phase === "live";

  const finishedSaved: ExperimentDetail | null = saved && isFinished(saved.status) ? saved : null;
  const fromStream = stream.experiment && isFinished(stream.experiment.status) ? stream.experiment : null;
  // A followed run only shows its result once the stream has finished.
  const waiting = live || (followId !== null && stream.phase === "idle");
  const record: ExperimentDetail | null = waiting ? null : (finishedSaved ?? fromStream);

  if (detail.loading && !runParam) return <p className="text-sm text-muted">Loading...</p>;
  if (!record && !followId && !streaming) {
    return (
      <div className="space-y-2">
        <p role="alert" className="text-sm text-bad">
          {detail.error?.message ?? "Experiment not found"}
        </p>
        <Link href="/experiments" className="text-sm text-accent hover:underline">
          Back to experiments
        </Link>
      </div>
    );
  }

  const direction = plan.data?.directions.find((d) => d.id === (record?.direction_id ?? saved?.direction_id));
  const shownId = record?.experiment_id ?? saved?.experiment_id ?? (id === "live" ? null : id);
  return (
    <ExperimentView
      title={direction ? `Experiment: ${direction.title}` : "Experiment"}
      hypothesis={direction?.hypothesis}
      record={record}
      steps={steps}
      live={live}
      elapsedMs={live ? stream.elapsedMs : undefined}
      error={stream.error}
      meta={
        <div className="mb-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
          <Link href="/experiments" className="hover:text-foreground">
            &larr; All experiments
          </Link>
          {record && (
            <>
              <span aria-hidden>·</span>
              <span>{fmtDate(record.created_at)}</span>
            </>
          )}
          {shownId && (
            <>
              <span aria-hidden>·</span>
              <span className="font-mono">{shownId}</span>
            </>
          )}
          {plan.data && (
            <>
              <span aria-hidden>·</span>
              <Link href={`/plans/${encodeURIComponent(plan.data.plan_id)}`} className="hover:text-foreground">
                Research plan
              </Link>
            </>
          )}
        </div>
      }
    />
  );
}

export default function Page({ params }: PageProps<"/experiments/[id]">) {
  const { id: raw } = use(params);
  const id = decodeURIComponent(raw);
  return (
    <Suspense fallback={<p className="text-sm text-muted">Loading...</p>}>
      <ExperimentPage id={id} />
    </Suspense>
  );
}
