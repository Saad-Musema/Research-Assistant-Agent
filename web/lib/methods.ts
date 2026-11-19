import type { Critique, Run } from "./types";

const RETRIEVAL_KEYS = ["embedding_model", "rrf_k", "retrieval_k", "retrieval_max_per_doc"];

/** Same rows and wording as the backend `methods_rows` (export/markdown.py). */
export function methodsRows(run: Run, critique: Critique | null): [string, string][] {
  const t = run.totals;
  const retrieval =
    RETRIEVAL_KEYS.filter((k) => k in run.config)
      .map((k) => `${k}=${String(run.config[k])}`)
      .join(", ") || "n/a";
  const verdicts = critique?.verdicts ?? [];
  const supported = verdicts.filter((v) => v.supported).length;
  return [
    ["Model", `${String(run.config.model ?? "")} (${String(run.config.provider ?? "")})`],
    ["Retrieval", retrieval],
    ["LLM calls", `${t.llm_calls} (${t.cached_calls} cached)`],
    ["Tool calls", String(t.tool_calls)],
    ["Tokens in/out", `${t.input_tokens} / ${t.output_tokens}`],
    ["Latency", `${(Math.round(t.latency_ms / 100) / 10).toFixed(1)} s`],
    ["Claims supported", `${supported} / ${verdicts.length}`],
    ["Run", `${run.run_id}, ${run.created_at}`],
  ];
}
