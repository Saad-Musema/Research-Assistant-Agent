import type { HandoffStep, Step } from "./types";
import { handoffInstruction } from "./run-model";

export function fmtTokens(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

export function fmtMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

export function fmtDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function fmtRelative(iso: string, now: number = Date.now()): string {
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return iso;
  const s = Math.round((now - t) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 30) return `${Math.round(s / 86400)} d ago`;
  return fmtDate(iso);
}

export function fmtMetric(v: number | null | undefined, digits = 2): string {
  return v == null ? "-" : v.toFixed(digits);
}

export interface StepStats {
  llmCalls: number;
  toolCalls: number;
  inputTokens: number;
  outputTokens: number;
}

export function stepStats(steps: Step[]): StepStats {
  let llmCalls = 0;
  let toolCalls = 0;
  let inputTokens = 0;
  let outputTokens = 0;
  for (const s of steps) {
    if (s.usage) {
      inputTokens += s.usage.input_tokens;
      outputTokens += s.usage.output_tokens;
    }
    if (s.kind === "llm") llmCalls += 1;
    if (s.kind === "tool") toolCalls += 1;
  }
  return { llmCalls, toolCalls, inputTokens, outputTokens };
}

function clip(s: string, n: number): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

function asText(v: unknown): string {
  if (v == null) return "";
  return typeof v === "string" ? v : JSON.stringify(v);
}

export interface StepLabel {
  title: string;
  detail: string;
  tags: string[];
}

function toolArg(args: Record<string, unknown>): string {
  for (const k of ["query", "q", "ids", "id", "url", "doc_id", "eid"]) {
    if (args[k] != null) return asText(args[k]);
  }
  const first = Object.values(args)[0];
  return first == null ? "" : asText(first);
}

/** Short human-readable label for a step. */
export function describeStep(s: Step): StepLabel {
  switch (s.kind) {
    case "plan": {
      const subs = s.output.sub_questions;
      const note = s.output.fallback ? ` (fallback: ${s.output.fallback})` : "";
      const list = subs.map((q) => q.text).join(" / ");
      return {
        title: "Plan",
        detail: clip(
          `${subs.length} sub-question${subs.length === 1 ? "" : "s"}: ${list}${note}`,
          220,
        ),
        tags: s.output.needs_comparison ? ["comparison"] : [],
      };
    }
    case "llm": {
      const o = s.output;
      const detail = o.tool_calls.length
        ? `calls ${o.tool_calls
            .map((c) => `${c.name}(${clip(toolArg(c.arguments), 60)})`)
            .join(", ")}`
        : clip(o.text, 160);
      const tags = [o.model];
      if (o.cached) tags.push("cached");
      return { title: "LLM", detail, tags };
    }
    case "tool":
      return {
        title: s.input.name,
        detail: clip(toolArg(s.input.arguments ?? {}), 160),
        tags: [],
      };
    case "critique": {
      const v = s.output.verdicts;
      const bad = v.filter((x) => !x.supported).length;
      const parts = [`${v.length - bad} supported`, `${bad} unsupported`];
      const inv = s.output.invalid_citations.length;
      const mm = s.output.quote_mismatches.length;
      if (inv) parts.push(`${inv} invalid citation${inv === 1 ? "" : "s"}`);
      if (mm) parts.push(`${mm} quote mismatch${mm === 1 ? "" : "es"}`);
      return { title: "Critique", detail: parts.join(", "), tags: [] };
    }
    case "handoff": {
      if (!("instruction" in s.input)) {
        return { title: "Handoff", detail: clip(handoffInstruction(s), 240), tags: [] };
      }
      const r = (s as HandoffStep).output;
      const tail = r.ok ? "" : ` [failed: ${r.error ?? "error"}]`;
      return {
        title: "Handoff",
        detail: clip(
          `${(s as HandoffStep).input.instruction} → ${r.summary} (${r.evidence_ids.length} evidence)${tail}`,
          240,
        ),
        tags: r.ok ? [] : ["failed"],
      };
    }
    case "final":
      if ("directions" in s.output)
        return { title: "Final", detail: `${s.output.directions.length} research directions`, tags: [] };
      if ("experiment_id" in s.output)
        return {
          title: "Final",
          detail: `experiment ${s.output.status}${s.output.verdict ? `, ${s.output.verdict}` : ""}`,
          tags: [],
        };
      return { title: "Final", detail: `status: ${s.output.status}`, tags: [] };
    case "error":
      return {
        title: "Error",
        detail: clip(s.output.error, 200),
        tags: [s.output.span_kind],
      };
  }
}
