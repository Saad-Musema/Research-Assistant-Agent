"use client";

import { useState } from "react";
import { AGENT_STYLE, laneFor } from "@/lib/agents";
import { describeStep, fmtMs, fmtTokens, stepStats } from "@/lib/format";
import { AGENTS, type AgentName, type Step } from "@/lib/types";

function Counter({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <span className="text-base font-semibold tabular-nums">{value}</span>
      <span className="text-xs text-muted">{label}</span>
    </div>
  );
}

function StepCard({ step, agent }: { step: Step; agent: AgentName }) {
  const [open, setOpen] = useState(false);
  const { title, detail, tags } = describeStep(step);
  const isError = step.kind === "error";
  return (
    <div
      className={`step-in min-w-0 rounded-md border border-l-4 border-line text-left ${AGENT_STYLE[agent].border} ${
        AGENT_STYLE[agent].tint
      } ${open ? "basis-full" : "w-60"}`}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="block w-full rounded-md px-2.5 py-1.5 text-left"
      >
        <span className="flex items-center gap-2 text-xs">
          <span className="font-mono text-muted">#{step.idx}</span>
          <span className={`font-semibold ${isError ? "text-bad" : ""}`}>{title}</span>
          {tags.map((t) => (
            <span
              key={t}
              className={`rounded border px-1 text-[10px] leading-4 ${
                t === "cached" ? "border-ok/40 text-ok" : "border-line text-muted"
              }`}
            >
              {t}
            </span>
          ))}
          <span className="ml-auto text-muted tabular-nums">
            {fmtMs(step.latency_ms)}
            {step.usage &&
              ` · ${fmtTokens(step.usage.input_tokens + step.usage.output_tokens)} tok`}
          </span>
        </span>
        <span
          className={`mt-0.5 block text-xs text-muted ${open ? "" : "line-clamp-2"}`}
        >
          {detail}
        </span>
      </button>
      {open && (
        <div className="grid gap-2 border-t border-line px-2.5 py-2 text-xs md:grid-cols-2">
          {(["input", "output"] as const).map((k) => (
            <div key={k} className="min-w-0">
              <div className="mb-1 uppercase tracking-wide text-muted">{k}</div>
              <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-surface p-2 font-mono text-[11px]">
                {typeof step[k] === "string" ? step[k] : JSON.stringify(step[k], null, 2)}
              </pre>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function CrewTimeline({
  steps,
  live,
  elapsedMs,
}: {
  steps: Step[];
  live: boolean;
  elapsedMs: number;
}) {
  const stats = stepStats(steps);
  const lastIdx = steps.length ? steps[steps.length - 1].idx : -1;
  const activeAgent = live && steps.length
    ? laneFor(steps[steps.length - 1].agent)
    : null;

  return (
    <section
      aria-label="Crew timeline"
      className="rounded-xl border border-line bg-surface shadow-sm"
    >
      <header className="flex flex-wrap items-center gap-x-6 gap-y-1 border-b border-line px-4 py-2.5">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          Crew timeline
          {live && <span className="pulse-dot h-2 w-2 rounded-full bg-ok" aria-label="live" />}
        </h2>
        <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-1">
          <Counter label="LLM calls" value={String(stats.llmCalls)} />
          <Counter label="tool calls" value={String(stats.toolCalls)} />
          <Counter
            label="tokens"
            value={`${fmtTokens(stats.inputTokens)} in / ${fmtTokens(stats.outputTokens)} out`}
          />
          <Counter label="elapsed" value={fmtMs(elapsedMs)} />
        </div>
      </header>
      <ol className="divide-y divide-line">
        {AGENTS.map((agent) => {
          const mine = steps.filter((s) => laneFor(s.agent) === agent);
          const style = AGENT_STYLE[agent];
          return (
            <li key={agent} className="flex gap-3 px-4 py-2.5">
              <div className="flex w-24 shrink-0 items-start gap-2 pt-1">
                <span
                  className={`mt-1 h-2.5 w-2.5 shrink-0 rounded-full ${style.dot} ${
                    activeAgent === agent ? "pulse-dot" : ""
                  }`}
                />
                <span className={`text-sm font-medium ${style.text}`}>{style.label}</span>
              </div>
              <div className="flex min-w-0 flex-1 flex-wrap gap-2">
                {mine.length === 0 ? (
                  <span className="pt-1 text-xs text-muted">idle</span>
                ) : (
                  mine.map((s) => (
                    <StepCard key={s.idx} step={s} agent={agent} />
                  ))
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {lastIdx < 0 && (
        <p className="border-t border-line px-4 py-2 text-xs text-muted">
          Steps appear here as the crew works.
        </p>
      )}
    </section>
  );
}
