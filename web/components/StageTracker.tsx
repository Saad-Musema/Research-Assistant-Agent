import type { RunProgress, Stage } from "@/lib/run-model";

function Node({ stage }: { stage: Stage }) {
  const { state } = stage;
  if (state === "done")
    return (
      <span className="grid h-6 w-6 place-items-center rounded-full bg-accent text-accent-fg">
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
          <path d="M2.5 6.3l2.3 2.3 4.7-5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </span>
    );
  if (state === "active")
    return (
      <span className="ring-pulse grid h-6 w-6 place-items-center rounded-full border-2 border-accent bg-surface">
        <span className="pulse-dot h-2 w-2 rounded-full bg-accent" />
      </span>
    );
  if (state === "skipped")
    return <span className="h-6 w-6 rounded-full border border-dashed border-line-strong bg-surface" />;
  return <span className="h-6 w-6 rounded-full border border-line-strong bg-surface" />;
}

export default function StageTracker({ progress }: { progress: RunProgress }) {
  const { stages, current } = progress;
  const currentLabel = stages.find((s) => s.id === current)?.label;
  return (
    <nav aria-label="Run stages" className="rounded-2xl border border-line bg-surface px-4 py-4 md:px-6">
      <p className="sr-only" role="status" aria-live="polite">
        {currentLabel ? `Stage: ${currentLabel}` : stages[stages.length - 1].state === "done" ? "Run complete" : ""}
      </p>
      <ol className="flex items-start">
        {stages.map((s, i) => (
          <li
            key={s.id}
            aria-current={s.state === "active" ? "step" : undefined}
            className="relative flex flex-1 flex-col items-center gap-2 text-center"
          >
            {i > 0 && (
              <span
                aria-hidden
                className={`absolute right-1/2 top-3 h-px w-full -translate-y-1/2 ${
                  s.state === "pending" ? "bg-line-strong" : "bg-accent"
                } ${s.state === "skipped" ? "!bg-transparent border-t border-dashed border-line-strong" : ""}`}
              />
            )}
            <span className="relative z-10">
              <Node stage={s} />
            </span>
            <span className="flex flex-col items-center gap-0.5">
              <span
                className={`text-[13px] ${
                  s.state === "active"
                    ? "font-semibold text-foreground"
                    : s.state === "pending" || s.state === "skipped"
                      ? "text-muted"
                      : "font-medium text-foreground"
                }`}
              >
                {s.label}
              </span>
              {s.id === "gather" && s.round > 1 && (
                <span className="rounded-full bg-warn/12 px-1.5 text-[11px] font-medium text-warn">
                  round {s.round}
                </span>
              )}
              {s.state === "skipped" && <span className="text-[11px] text-muted">skipped</span>}
            </span>
          </li>
        ))}
      </ol>
    </nav>
  );
}
