"use client";

import { useEffect, useState } from "react";
import { AGENT_STYLE } from "@/lib/agents";
import { describeStep, fmtMs, fmtTokens } from "@/lib/format";
import type { Step } from "@/lib/types";

function pretty(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v, null, 2);
}

function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setDone(true);
          setTimeout(() => setDone(false), 1200);
        } catch {
          /* clipboard unavailable */
        }
      }}
      className="rounded-md border border-line px-2 py-0.5 text-xs text-muted hover:bg-surface-2 hover:text-foreground"
    >
      {done ? "Copied" : label}
    </button>
  );
}

function TraceRow({ step }: { step: Step }) {
  const [open, setOpen] = useState(false);
  const { title, detail } = describeStep(step);
  const agent = step.agent in AGENT_STYLE ? (step.agent as keyof typeof AGENT_STYLE) : "supervisor";
  return (
    <li className="border-b border-line last:border-0">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-start gap-2.5 px-4 py-2.5 text-left hover:bg-surface-2"
      >
        <span className="w-6 shrink-0 pt-px text-right font-mono text-[11px] text-muted">{step.idx}</span>
        <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${AGENT_STYLE[agent].dot}`} />
        <span className="min-w-0 flex-1">
          <span className="flex items-baseline gap-2 text-[13px]">
            <span className="font-medium">{title}</span>
            <span className="text-xs text-muted">{step.agent}</span>
            <span className="ml-auto shrink-0 text-xs tabular-nums text-muted">
              {fmtMs(step.latency_ms)}
              {step.usage && ` · ${fmtTokens(step.usage.input_tokens + step.usage.output_tokens)} tok`}
            </span>
          </span>
          <span className="mt-0.5 line-clamp-1 block text-xs text-muted">{detail}</span>
        </span>
      </button>
      {open && (
        <div className="space-y-3 bg-surface-2/50 px-4 pb-4 pt-2">
          {(["input", "output"] as const).map((k) => (
            <div key={k}>
              <div className="mb-1 flex items-center justify-between">
                <span className="eyebrow">{k}</span>
                <CopyButton text={pretty(step[k])} />
              </div>
              <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-line bg-background p-3 font-mono text-[11.5px] leading-relaxed">
                {pretty(step[k])}
              </pre>
            </div>
          ))}
        </div>
      )}
    </li>
  );
}

export default function TraceDrawer({ steps, onClose }: { steps: Step[]; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Close developer view"
        onClick={onClose}
        className="absolute inset-0 bg-black/40"
      />
      <aside
        role="dialog"
        aria-label="Developer view: raw trace"
        className="drawer-in relative flex h-full w-full max-w-[680px] flex-col border-l border-line bg-surface shadow-2xl"
      >
        <header className="flex items-center gap-3 border-b border-line px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold">Developer view</h2>
            <p className="text-xs text-muted">{steps.length} recorded steps with raw input and output</p>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <CopyButton text={JSON.stringify(steps, null, 2)} label="Copy all JSON" />
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="rounded-md px-2 py-0.5 text-lg leading-none text-muted hover:bg-surface-2 hover:text-foreground"
            >
              ×
            </button>
          </div>
        </header>
        <ol className="flex-1 overflow-y-auto">
          {steps.map((s) => (
            <TraceRow key={s.idx} step={s} />
          ))}
        </ol>
      </aside>
    </div>
  );
}
