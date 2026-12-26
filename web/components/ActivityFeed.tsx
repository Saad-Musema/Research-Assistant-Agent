"use client";

import { useEffect, useRef, useState } from "react";
import { AGENT_STYLE, AgentDot } from "@/lib/agents";
import { fmtMs, fmtTokens } from "@/lib/format";
import type { TaskStatus, TaskView } from "@/lib/run-model";
import type { Route, Step } from "@/lib/types";

const STATUS: Record<TaskStatus, { label: string; cls: string }> = {
  running: { label: "Working", cls: "text-accent" },
  done: { label: "Done", cls: "text-ok" },
  stopped: { label: "Step limit", cls: "text-warn" },
  error: { label: "Error", cls: "text-bad" },
};

const ROUTE_LABEL: Record<Route, string> = { library: "library", arxiv: "arXiv", both: "library + arXiv" };

function StatusMark({ status }: { status: TaskStatus }) {
  const s = STATUS[status];
  return (
    <span className={`flex shrink-0 items-center gap-1.5 text-xs font-medium ${s.cls}`}>
      {status === "running" ? (
        <span className="pulse-dot h-1.5 w-1.5 rounded-full bg-current" />
      ) : status === "done" ? (
        <span aria-hidden>✓</span>
      ) : (
        <span aria-hidden>●</span>
      )}
      {s.label}
    </span>
  );
}

function clip(s: string, n: number): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

function argText(args: Record<string, unknown>): string {
  for (const k of ["query", "q", "eid", "ids", "id", "url", "doc_id"]) {
    if (args[k] != null) return String(args[k]);
  }
  const first = Object.values(args)[0];
  return first == null ? "" : String(first);
}

function StepRow({ step }: { step: Step }) {
  if (step.kind === "tool") {
    // Sandbox calls take no arguments worth showing; their output is the result.
    const detail = step.agent === "sandbox" ? step.output : argText(step.input.arguments ?? {});
    const extra =
      step.input.name === "read_chunk" && step.input.arguments?.neighbors
        ? ` +${String(step.input.arguments.neighbors)} neighbours`
        : "";
    return (
      <li className="flex items-baseline gap-2 py-1">
        <span className="shrink-0 rounded bg-surface-2 px-1.5 py-px font-mono text-[11px]">
          {step.input.name}
        </span>
        <span className="min-w-0 flex-1 truncate text-muted" title={detail}>
          {clip(detail, 90)}
          {extra}
        </span>
        <span className="shrink-0 tabular-nums text-muted">{fmtMs(step.latency_ms)}</span>
      </li>
    );
  }
  if (step.kind === "llm") {
    const calls = step.output.tool_calls.map((c) => c.name);
    return (
      <li className="flex items-baseline gap-2 py-1">
        <span className="shrink-0 rounded border border-line px-1.5 py-px text-[11px] text-muted">model</span>
        <span className="min-w-0 flex-1 truncate text-muted">
          {calls.length ? `chose ${calls.join(", ")}` : "wrote a response"}
          {step.usage && ` · ${fmtTokens(step.usage.input_tokens)} in / ${fmtTokens(step.usage.output_tokens)} out`}
        </span>
        {step.output.cached && (
          <span className="shrink-0 rounded bg-ok/12 px-1.5 py-px text-[11px] font-medium text-ok">cached</span>
        )}
        <span className="shrink-0 tabular-nums text-muted">{fmtMs(step.latency_ms)}</span>
      </li>
    );
  }
  return null;
}

function Counts({ t }: { t: TaskView }) {
  const parts: string[] = [];
  if (t.searches.length) parts.push(`${t.searches.length} search${t.searches.length === 1 ? "" : "es"}`);
  if (t.passagesRead) parts.push(`read ${t.passagesRead} passage${t.passagesRead === 1 ? "" : "s"}`);
  if (t.evidenceCount) parts.push(`${t.evidenceCount} evidence`);
  if (t.modelCalls) parts.push(`${t.modelCalls} model call${t.modelCalls === 1 ? "" : "s"}`);
  if (t.elapsedMs) parts.push(fmtMs(t.elapsedMs));
  if (!parts.length) return null;
  return <p className="mt-2 text-xs tabular-nums text-muted">{parts.join(" · ")}</p>;
}

function TaskCard({ t }: { t: TaskView }) {
  const [open, setOpen] = useState(false);
  const [allQueries, setAllQueries] = useState(false);
  const style = AGENT_STYLE[t.agent];
  const running = t.status === "running";
  const queries = allQueries ? t.searches : t.searches.slice(0, 4);

  return (
    <li
      className={`step-in rounded-xl border bg-surface p-3.5 transition-colors ${
        running ? "border-accent/50" : "border-line"
      }`}
    >
      <div className="flex items-center gap-2">
        <AgentDot agent={t.agent} className={running ? "pulse-dot" : ""} />
        <span className="text-sm font-semibold">{style.label}</span>
        {t.round > 1 && (
          <span className="rounded-full bg-warn/12 px-2 py-px text-[11px] font-medium text-warn">
            round {t.round}
          </span>
        )}
        <span className="ml-auto">
          <StatusMark status={t.status} />
        </span>
      </div>

      {t.plan ? (
        <>
          <p className="mt-2 text-[13px] leading-relaxed">
            {t.plan.sub_questions.length} sub-question{t.plan.sub_questions.length === 1 ? "" : "s"}
            {t.plan.needs_comparison && <span className="text-muted"> · needs a comparison</span>}
          </p>
          <ol className="mt-2 space-y-2">
            {t.plan.sub_questions.map((q, i) => (
              <li key={q.id} className="flex gap-2 text-[13px] leading-snug">
                <span className="mt-px w-4 shrink-0 text-right text-xs tabular-nums text-muted">{i + 1}</span>
                <span className="min-w-0 flex-1">
                  {q.text}
                  <span className="ml-1.5 whitespace-nowrap rounded-full border border-line px-1.5 py-px text-[11px] text-muted">
                    {ROUTE_LABEL[q.route]}
                  </span>
                </span>
              </li>
            ))}
          </ol>
          {t.plan.fallback && <p className="mt-2 text-xs text-warn">Fallback plan: {t.plan.fallback}</p>}
        </>
      ) : (
        <>
          {t.instruction ? (
            <p className="mt-2 text-[13px] leading-relaxed">{t.instruction}</p>
          ) : (
            <p className="mt-2 text-[13px] text-muted">{style.role}…</p>
          )}
          {t.searches.length > 0 && (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {queries.map((q, i) => (
                <span
                  key={i}
                  title={q.query}
                  className="max-w-full truncate rounded-full border border-line bg-surface-2 px-2.5 py-0.5 text-[11.5px] text-foreground/85"
                >
                  {q.query}
                </span>
              ))}
              {!allQueries && t.searches.length > 4 && (
                <button
                  type="button"
                  onClick={() => setAllQueries(true)}
                  className="rounded-full px-2 py-0.5 text-[11.5px] text-accent hover:underline"
                >
                  +{t.searches.length - 4} more
                </button>
              )}
            </div>
          )}
          {t.summary && (
            <p className="mt-2.5 border-l-2 border-line-strong pl-2.5 text-[13px] leading-relaxed text-muted">
              {t.summary}
            </p>
          )}
          {t.error && <p className="mt-2 text-xs text-bad">{t.error}</p>}
        </>
      )}

      <Counts t={t} />

      {t.steps.length > 0 && (
        <div className="mt-2.5">
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setOpen((o) => !o)}
            className="flex items-center gap-1 text-xs font-medium text-muted hover:text-foreground"
          >
            <span aria-hidden className={`inline-block transition-transform ${open ? "rotate-90" : ""}`}>
              ▸
            </span>
            {open ? "Hide steps" : "Show steps"} ({t.steps.length})
          </button>
          {open && (
            <ul className="mt-1.5 divide-y divide-line/60 border-t border-line text-xs">
              {t.steps.map((s) => (
                <StepRow key={s.idx} step={s} />
              ))}
            </ul>
          )}
        </div>
      )}
    </li>
  );
}

export default function ActivityFeed({ tasks, live }: { tasks: TaskView[]; live: boolean }) {
  const scroller = useRef<HTMLDivElement>(null);
  const [collapsed, setCollapsed] = useState(false);
  const n = tasks.length;
  const last = tasks[n - 1];
  const tick = `${n}-${last?.steps.length ?? 0}-${last?.status ?? ""}`;

  useEffect(() => {
    if (!live) return;
    const el = scroller.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [live, tick]);

  return (
    <aside aria-label="Crew activity" className="min-w-0">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="eyebrow flex items-center gap-2">
          Crew activity
          {live && <span className="pulse-dot h-1.5 w-1.5 rounded-full bg-accent" aria-label="live" />}
        </h2>
        <button
          type="button"
          onClick={() => setCollapsed((c) => !c)}
          aria-expanded={!collapsed}
          className="text-xs text-muted hover:text-foreground desk:hidden"
        >
          {collapsed ? "Show" : "Hide"} ({n})
        </button>
      </div>
      <div
        ref={scroller}
        className={`${collapsed ? "hidden desk:block" : ""} desk:max-h-[calc(100vh-9rem)] desk:overflow-y-auto desk:pr-1 thin-scroll`}
      >
        {n === 0 ? (
          <p className="rounded-xl border border-dashed border-line-strong p-4 text-[13px] text-muted">
            The crew has not started yet.
          </p>
        ) : (
          <ol className="space-y-2.5" aria-live="polite" aria-relevant="additions">
            {tasks.map((t) => (
              <TaskCard key={t.key} t={t} />
            ))}
          </ol>
        )}
      </div>
    </aside>
  );
}
