"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import BriefPanel from "@/components/BriefPanel";
import CrewTimeline from "@/components/CrewTimeline";
import { REPLAY_INTERVAL_MS, getRun } from "@/lib/api";
import { fmtDate } from "@/lib/format";
import { useFetch, useRunStream } from "@/lib/hooks";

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
  // null = show everything; a number = replay in progress
  const [shown, setShown] = useState<number | null>(null);
  const total = data?.run.steps.length ?? 0;

  useEffect(() => {
    if (shown === null) return;
    if (shown >= total) {
      const id = setTimeout(() => setShown(null), 0);
      return () => clearTimeout(id);
    }
    const id = setTimeout(() => setShown(shown + 1), REPLAY_INTERVAL_MS);
    return () => clearTimeout(id);
  }, [shown, total]);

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
  const brief = running ? stream.brief : data.brief;
  const replaying = shown !== null;
  const liveSteps = stream.steps.length ? stream.steps : run.steps;
  const steps = running ? liveSteps : replaying ? run.steps.slice(0, shown) : run.steps;

  return (
    <div className="space-y-5">
      <div>
        <Link href="/runs" className="text-xs text-muted hover:text-foreground">
          &larr; All runs
        </Link>
        <div className="mt-1 flex flex-wrap items-start gap-3">
          <div className="min-w-0 flex-1">
            <h1 className="text-xl font-semibold leading-snug tracking-tight">
              {run.question}
            </h1>
            <p className="font-mono text-xs text-muted">
              {run.run_id} · {fmtDate(run.created_at)}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShown(0)}
            disabled={replaying || running}
            className="rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium hover:bg-surface-2 disabled:opacity-40"
          >
            {running ? "Running..." : replaying ? "Replaying..." : "Replay"}
          </button>
        </div>
      </div>

      <CrewTimeline
        steps={steps}
        live={replaying || running}
        elapsedMs={running ? stream.elapsedMs : wallMs(steps)}
      />
      {running && stream.error && (
        <p role="alert" className="text-sm text-bad">
          Run failed: {stream.error}
        </p>
      )}
      {brief && !replaying && <BriefPanel brief={brief} />}
      {!brief && !replaying && !running && (
        <p className="text-sm text-muted">This run has no brief (it may have failed).</p>
      )}
    </div>
  );
}

/** Wall-clock span of the steps; summing latencies double-counts nested spans. */
function wallMs(steps: { started_at: number; latency_ms: number }[]): number {
  if (!steps.length) return 0;
  const start = Math.min(...steps.map((s) => s.started_at));
  const end = Math.max(...steps.map((s) => s.started_at + s.latency_ms / 1000));
  return (end - start) * 1000;
}
