"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import StatusBadge from "@/components/StatusBadge";
import { listRuns } from "@/lib/api";
import { fmtDate, fmtMs, fmtRelative, fmtTokens } from "@/lib/format";
import { useFetch } from "@/lib/hooks";

export default function RunsPage() {
  const { data, error, loading } = useFetch(listRuns);
  const router = useRouter();

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Runs</h1>
        <p className="mt-1 text-sm text-muted">
          Every question the crew has answered, newest first. Open one to replay it.
        </p>
      </div>

      {loading && (
        <div className="space-y-2" aria-hidden>
          {[0, 1, 2].map((i) => (
            <div key={i} className="skeleton h-14 w-full" />
          ))}
        </div>
      )}
      {error && (
        <p role="alert" className="text-sm text-bad">
          {error.message}
        </p>
      )}
      {data && data.length === 0 && (
        <p className="rounded-2xl border border-dashed border-line-strong p-10 text-center text-sm text-muted">
          No runs yet.{" "}
          <Link href="/" className="text-accent hover:underline">
            Ask a question
          </Link>
          .
        </p>
      )}
      {data && data.length > 0 && (
        <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
          <table className="w-full min-w-[680px] text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="px-5 py-3 font-medium">Question</th>
                <th className="px-3 py-3 font-medium">Status</th>
                <th className="px-3 py-3 font-medium">When</th>
                <th className="px-3 py-3 text-right font-medium">Duration</th>
                <th className="px-3 py-3 text-right font-medium">Calls</th>
                <th className="px-5 py-3 text-right font-medium">Tokens</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {data.map((r) => {
                const href = `/runs/${encodeURIComponent(r.run_id)}`;
                return (
                  <tr
                    key={r.run_id}
                    onClick={() => router.push(href)}
                    className="cursor-pointer transition-colors hover:bg-surface-2"
                  >
                    <td className="max-w-md px-5 py-3.5">
                      <Link href={href} className="line-clamp-2 font-medium leading-snug hover:text-accent">
                        {(r.kind === "plan" || r.kind === "experiment") && (
                          <span className="mr-2 rounded bg-surface-2 px-1.5 py-px align-middle text-[11px] font-medium text-muted">
                            {r.kind}
                          </span>
                        )}
                        {r.question}
                      </Link>
                    </td>
                    <td className="px-3 py-3.5">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="whitespace-nowrap px-3 py-3.5 text-muted" title={fmtDate(r.created_at)}>
                      {fmtRelative(r.created_at)}
                    </td>
                    <td className="whitespace-nowrap px-3 py-3.5 text-right tabular-nums text-muted">
                      {fmtMs(r.totals.latency_ms)}
                    </td>
                    <td className="px-3 py-3.5 text-right tabular-nums text-muted">{r.totals.llm_calls}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-right tabular-nums text-muted">
                      {fmtTokens(r.totals.input_tokens + r.totals.output_tokens)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
