"use client";

import Link from "next/link";
import StatusBadge from "@/components/StatusBadge";
import { ApiError, getEvalLatest } from "@/lib/api";
import { fmtMetric, fmtMs } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { MetricStat } from "@/lib/types";

const CARDS: { key: string; label: string }[] = [
  { key: "refusal_correct", label: "Refusal accuracy" },
  { key: "doc_recall", label: "Doc recall" },
  { key: "citation_validity", label: "Citation validity" },
  { key: "citation_precision", label: "Citation precision" },
];

function isStat(v: unknown): v is MetricStat {
  return typeof v === "object" && v !== null && "mean" in v;
}

export default function EvalPage() {
  const { data, error, loading } = useFetch(getEvalLatest);

  const header = (
    <div>
      <h1 className="text-xl font-semibold tracking-tight">Eval</h1>
      <p className="text-sm text-muted">Latest evaluation report.</p>
    </div>
  );

  if (loading) {
    return (
      <div className="space-y-5">
        {header}
        <p className="text-sm text-muted">Loading...</p>
      </div>
    );
  }
  if (error instanceof ApiError && error.status === 404) {
    return (
      <div className="space-y-5">
        {header}
        <div className="rounded-xl border border-dashed border-line p-10 text-center text-sm text-muted">
          <p className="font-medium text-foreground">No evaluation has been run yet.</p>
          <p className="mt-1">
            Run <code className="rounded bg-surface-2 px-1.5 py-0.5 font-mono">ra eval</code> and reload this page.
          </p>
        </div>
      </div>
    );
  }
  if (error || !data) {
    return (
      <div className="space-y-5">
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
    <div className="space-y-5">
      {header}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-3">
        {CARDS.map(({ key, label }) => {
          const s = summary[key];
          return (
            <div key={key} className="rounded-xl border border-line bg-surface p-4 shadow-sm">
              <p className="text-xs uppercase tracking-wide text-muted">{label}</p>
              {isStat(s) ? (
                <>
                  <p className="mt-1 text-2xl font-semibold tabular-nums">
                    {s.mean.toFixed(2)}
                    <span className="ml-1.5 text-sm font-normal text-muted">
                      ± {s.std.toFixed(2)}
                    </span>
                  </p>
                  <p className="text-xs text-muted">n = {s.n}</p>
                </>
              ) : (
                <p className="mt-1 text-2xl font-semibold text-muted">-</p>
              )}
            </div>
          );
        })}
        <div className="rounded-xl border border-line bg-surface p-4 shadow-sm">
          <p className="text-xs uppercase tracking-wide text-muted">Latency</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">
            {fmtMs(summary.latency_p50_ms)}
            <span className="ml-1.5 text-sm font-normal text-muted">p50</span>
          </p>
          <p className="text-xs text-muted">p95 {fmtMs(summary.latency_p95_ms)}</p>
        </div>
        <div className="rounded-xl border border-line bg-surface p-4 shadow-sm">
          <p className="text-xs uppercase tracking-wide text-muted">Errors</p>
          <p
            className={`mt-1 text-2xl font-semibold tabular-nums ${
              summary.errors > 0 ? "text-bad" : ""
            }`}
          >
            {summary.errors}
          </p>
        </div>
      </div>

      <p className="text-xs text-muted">
        {model || "unknown model"} · {data.n_items} items × {data.repeats} repeat
        {data.repeats === 1 ? "" : "s"}
        {data.config?.replay ? " · replayed from cache" : ""} ·{" "}
        {Math.round((summary.cached_fraction ?? 0) * 100)}% cached calls · {summary.degraded ?? 0}{" "}
        degraded. Values are mean ± std across repeats.
      </p>

      <div className="overflow-x-auto rounded-xl border border-line bg-surface shadow-sm">
        <table className="w-full min-w-[720px] text-left text-sm">
          <thead className="bg-surface-2 text-xs uppercase tracking-wide text-muted">
            <tr>
              <th className="px-3 py-2 font-medium">Item</th>
              <th className="px-3 py-2 font-medium">#</th>
              <th className="px-3 py-2 font-medium">Status</th>
              <th className="px-3 py-2 text-right font-medium">Recall</th>
              <th className="px-3 py-2 text-right font-medium">Validity</th>
              <th className="px-3 py-2 text-right font-medium">Precision</th>
              <th className="px-3 py-2 text-right font-medium">Refusal ok</th>
              <th className="px-3 py-2 text-right font-medium">Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {data.per_item.map((r) => (
              <tr key={`${r.item_id}-${r.repeat}`}>
                <td className="px-3 py-2 font-mono text-xs">
                  {r.run_id ? (
                    <Link href={`/runs/${encodeURIComponent(r.run_id)}`} className="hover:text-accent">
                      {r.item_id}
                    </Link>
                  ) : (
                    r.item_id
                  )}
                </td>
                <td className="px-3 py-2 tabular-nums text-muted">{r.repeat}</td>
                <td className="px-3 py-2">
                  <StatusBadge status={r.error ? "error" : r.status} />
                </td>
                <td className="px-3 py-2 text-right tabular-nums">{fmtMetric(r.doc_recall)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{fmtMetric(r.citation_validity)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{fmtMetric(r.citation_precision)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{fmtMetric(r.refusal_correct, 0)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right tabular-nums">{fmtMs(r.latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
