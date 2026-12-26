"use client";

import Link from "next/link";
import StatusBadge from "@/components/StatusBadge";
import { ApiError, getEvalLatest } from "@/lib/api";
import { fmtMetric, fmtMs, fmtTokens } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { MetricStat } from "@/lib/types";

const CARDS: { key: string; label: string; hint: string }[] = [
  { key: "doc_recall", label: "Doc recall", hint: "Expected papers that were cited" },
  { key: "citation_validity", label: "Citation validity", hint: "Cited passages that exist and match" },
  { key: "citation_precision", label: "Citation precision", hint: "Cited papers that were expected" },
  { key: "refusal_correct", label: "Refusal accuracy", hint: "Unanswerable questions refused" },
];

function isStat(v: unknown): v is MetricStat {
  return typeof v === "object" && v !== null && "mean" in v;
}

function Bar({ stat }: { stat: MetricStat }) {
  const pct = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  const lo = stat.mean - stat.std;
  const hi = stat.mean + stat.std;
  return (
    <div
      className="relative mt-3 h-1.5 rounded-full bg-surface-2"
      role="img"
      aria-label={`mean ${stat.mean.toFixed(2)}, plus or minus ${stat.std.toFixed(2)}`}
    >
      <div className="absolute inset-y-0 left-0 rounded-full bg-accent" style={{ width: pct(stat.mean) }} />
      {stat.std > 0 && (
        <div
          className="absolute -inset-y-[3px] rounded-sm border-x-2 border-foreground/40"
          style={{ left: pct(lo), width: `calc(${pct(hi)} - ${pct(lo)})` }}
        />
      )}
    </div>
  );
}

export default function EvalPage() {
  const { data, error, loading } = useFetch(getEvalLatest);

  const header = (
    <div>
      <h1 className="text-2xl font-semibold tracking-tight">Eval</h1>
      <p className="mt-1 text-sm text-muted">How the crew scores on the demo question set.</p>
    </div>
  );

  if (loading) {
    return (
      <div className="mx-auto max-w-5xl space-y-6">
        {header}
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4" aria-hidden>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="skeleton h-28" />
          ))}
        </div>
      </div>
    );
  }
  if (error instanceof ApiError && error.status === 404) {
    return (
      <div className="mx-auto max-w-5xl space-y-6">
        {header}
        <div className="rounded-2xl border border-dashed border-line-strong px-6 py-14 text-center">
          <p className="text-base font-medium">No evaluation has been run yet</p>
          <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-muted">
            The eval replays a fixed question set through the crew and scores recall, citations and refusals.
            Run it from the terminal, then reload this page.
          </p>
          <pre className="mx-auto mt-4 w-fit rounded-lg border border-line bg-surface px-4 py-2 font-mono text-sm">
            ra eval
          </pre>
        </div>
      </div>
    );
  }
  if (error || !data) {
    return (
      <div className="mx-auto max-w-5xl space-y-6">
        {header}
        <p role="alert" className="text-sm text-bad">
          {error?.message ?? "Could not load the report"}
        </p>
      </div>
    );
  }

  const { summary } = data;
  const model = [data.config.provider, data.config.model].filter(Boolean).join(" / ");

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      {header}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {CARDS.map(({ key, label, hint }) => {
          const s = summary[key];
          return (
            <div key={key} className="rounded-2xl border border-line bg-surface p-4">
              <p className="eyebrow">{label}</p>
              {isStat(s) ? (
                <>
                  <p className="mt-2 text-3xl font-semibold tabular-nums">
                    {s.mean.toFixed(2)}
                    <span className="ml-1.5 text-sm font-normal text-muted">± {s.std.toFixed(2)}</span>
                  </p>
                  <Bar stat={s} />
                  <p className="mt-2.5 text-xs text-muted">
                    {hint} · n = {s.n}
                  </p>
                </>
              ) : (
                <p className="mt-2 text-3xl font-semibold text-muted">-</p>
              )}
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-line bg-surface p-4">
          <p className="eyebrow">Latency</p>
          <p className="mt-2 text-xl font-semibold tabular-nums">
            {fmtMs(summary.latency_p50_ms)} <span className="text-sm font-normal text-muted">p50</span>
          </p>
          <p className="text-xs text-muted">p95 {fmtMs(summary.latency_p95_ms)}</p>
        </div>
        <div className="rounded-2xl border border-line bg-surface p-4">
          <p className="eyebrow">Mean tokens</p>
          <p className="mt-2 text-xl font-semibold tabular-nums">
            {fmtTokens(summary.mean_input_tokens)} <span className="text-sm font-normal text-muted">in</span>
          </p>
          <p className="text-xs text-muted">{fmtTokens(summary.mean_output_tokens)} out</p>
        </div>
        <div className="rounded-2xl border border-line bg-surface p-4">
          <p className="eyebrow">Cached calls</p>
          <p className="mt-2 text-xl font-semibold tabular-nums">{Math.round((summary.cached_fraction ?? 0) * 100)}%</p>
        </div>
        <div className="rounded-2xl border border-line bg-surface p-4">
          <p className="eyebrow">Errors · degraded</p>
          <p className={`mt-2 text-xl font-semibold tabular-nums ${summary.errors > 0 ? "text-bad" : ""}`}>
            {summary.errors} <span className="text-sm font-normal text-muted">· {summary.degraded ?? 0}</span>
          </p>
        </div>
      </div>

      <p className="text-xs leading-relaxed text-muted">
        <span className="font-mono">{model || "unknown model"}</span> · {data.n_items} items × {data.repeats} repeat
        {data.repeats === 1 ? "" : "s"}
        {data.config?.replay ? " · replayed from cache" : ""}. Values are mean ± std across repeats; the bar marks
        the mean with its ± std range.
      </p>

      <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
        <table className="w-full min-w-[720px] text-left text-sm">
          <thead className="text-xs text-muted">
            <tr className="border-b border-line">
              <th className="px-4 py-3 font-medium">Item</th>
              <th className="px-3 py-3 font-medium">Repeat</th>
              <th className="px-3 py-3 font-medium">Status</th>
              <th className="px-3 py-3 text-right font-medium">Recall</th>
              <th className="px-3 py-3 text-right font-medium">Validity</th>
              <th className="px-3 py-3 text-right font-medium">Precision</th>
              <th className="px-3 py-3 text-right font-medium">Refusal ok</th>
              <th className="px-4 py-3 text-right font-medium">Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {data.per_item.map((r) => (
              <tr key={`${r.item_id}-${r.repeat}`} className="hover:bg-surface-2">
                <td className="px-4 py-3 font-mono text-xs">
                  {r.run_id ? (
                    <Link href={`/runs/${encodeURIComponent(r.run_id)}`} className="text-accent hover:underline">
                      {r.item_id}
                    </Link>
                  ) : (
                    r.item_id
                  )}
                </td>
                <td className="px-3 py-3 tabular-nums text-muted">{r.repeat + 1}</td>
                <td className="px-3 py-3">
                  <StatusBadge status={r.error ? "error" : r.status} />
                </td>
                <td className="px-3 py-3 text-right tabular-nums">{fmtMetric(r.doc_recall)}</td>
                <td className="px-3 py-3 text-right tabular-nums">{fmtMetric(r.citation_validity)}</td>
                <td className="px-3 py-3 text-right tabular-nums">{fmtMetric(r.citation_precision)}</td>
                <td className="px-3 py-3 text-right tabular-nums">{fmtMetric(r.refusal_correct, 0)}</td>
                <td className="whitespace-nowrap px-4 py-3 text-right tabular-nums text-muted">
                  {fmtMs(r.latency_ms)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
