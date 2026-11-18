"use client";

import { useEffect, useRef, useState } from "react";
import BriefPanel from "@/components/BriefPanel";
import CrewTimeline from "@/components/CrewTimeline";
import Toast, { useToast } from "@/components/Toast";
import { ApiError, ask } from "@/lib/api";
import { useRunStream } from "@/lib/hooks";

const EXAMPLE =
  "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?";

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [arxiv, setArxiv] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const stream = useRunStream();
  const toast = useToast();
  const briefRef = useRef<HTMLDivElement>(null);

  const live = submitting || stream.phase === "live";
  const started = stream.phase !== "idle";

  useEffect(() => {
    if (stream.brief) briefRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [stream.brief]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || live) return;
    setSubmitting(true);
    try {
      const { run_id } = await ask(q, arxiv);
      stream.start(run_id);
    } catch (err) {
      toast.show(
        err instanceof ApiError && err.status === 409
          ? "A run is already in progress. Wait for it to finish."
          : err instanceof Error
            ? err.message
            : "Could not start the run",
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Ask the crew</h1>
        <p className="text-sm text-muted">
          Six agents plan, search, compare, write and check a cited brief.
        </p>
      </div>

      <form
        onSubmit={submit}
        className="rounded-xl border border-line bg-surface p-4 shadow-sm"
      >
        <label htmlFor="question" className="sr-only">
          Research question
        </label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(e);
          }}
          rows={3}
          placeholder="Ask a research question..."
          className="w-full resize-y rounded-lg border border-line bg-background px-3 py-2 text-sm placeholder:text-muted"
        />
        <div className="mt-3 flex flex-wrap items-center gap-4">
          <label className="flex cursor-pointer items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={arxiv}
              onChange={(e) => setArxiv(e.target.checked)}
              className="h-4 w-4 accent-[var(--accent)]"
            />
            Search arXiv
          </label>
          <button
            type="button"
            onClick={() => setQuestion(EXAMPLE)}
            className="text-sm text-accent hover:underline"
          >
            Use example question
          </button>
          <button
            type="submit"
            disabled={live || !question.trim()}
            className="ml-auto rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-white transition-opacity enabled:hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40 dark:text-black"
          >
            {live ? "Running..." : "Run"}
          </button>
        </div>
      </form>

      {stream.error && (
        <p role="alert" className="rounded-lg border border-bad/30 bg-bad/10 px-4 py-2 text-sm text-bad">
          Run failed: {stream.error}
        </p>
      )}

      {started && (
        <CrewTimeline
          steps={stream.steps}
          live={stream.phase === "live"}
          elapsedMs={stream.elapsedMs}
        />
      )}
      <div ref={briefRef} className="scroll-mt-4">
        {stream.brief && <BriefPanel brief={stream.brief} />}
      </div>

      <Toast message={toast.message} onDismiss={toast.dismiss} />
    </div>
  );
}
