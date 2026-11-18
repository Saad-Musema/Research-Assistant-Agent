import type { Step } from "./types";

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
      llmCalls += 1;
      inputTokens += s.usage.input_tokens;
      outputTokens += s.usage.output_tokens;
    }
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
}

/** Short human-readable label for a step; tolerant of unknown payload shapes. */
export function describeStep(s: Step): StepLabel {
  const input = s.input ?? {};
  const output = s.output ?? {};
  switch (s.kind) {
    case "plan": {
      const subs = Array.isArray(output.sub_questions) ? output.sub_questions : [];
      return {
        title: "Plan",
        detail: subs.length
          ? `${subs.length} sub-questions: ${subs.map((q: { text?: string }) => q.text ?? "").join(" / ")}`
          : clip(asText(output), 160),
      };
    }
    case "handoff":
      return {
        title: "Handoff",
        detail: clip(asText(input.instruction ?? input), 160),
      };
    case "tool": {
      const args = input.arguments ?? {};
      const q = args.query ?? args.q ?? args.ids ?? asText(args);
      return { title: String(input.name ?? "tool"), detail: clip(asText(q), 160) };
    }
    case "llm":
      return { title: "LLM", detail: clip(asText(output), 160) };
    case "critique": {
      const n = Array.isArray(output.unsupported_claims)
        ? output.unsupported_claims.length
        : 0;
      return {
        title: "Critique",
        detail: `${output.verdict ?? "reviewed"}; ${n} unsupported claim${n === 1 ? "" : "s"}`,
      };
    }
    case "final":
      return { title: "Final", detail: `status: ${output.status ?? "done"}` };
    case "error":
      return {
        title: "Error",
        detail: clip(asText(output.message ?? output), 160),
      };
    default:
      return { title: String(s.kind), detail: clip(asText(output), 160) };
  }
}
