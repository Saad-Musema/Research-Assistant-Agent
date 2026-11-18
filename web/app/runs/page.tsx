"use client";

import Link from "next/link";
import StatusBadge from "@/components/StatusBadge";
import { listRuns } from "@/lib/api";
import { fmtDate, fmtTokens } from "@/lib/format";
import { useFetch } from "@/lib/hooks";

export default function RunsPage() {
  const { data, error, loading } = useFetch(listRuns);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Runs</h1>
        <p className="text-sm text-muted">Every question the crew has answered, newest first.</p>
      </div>

      {loading && <p className="text-sm text-muted">Loading...</p>}
      {error && (
        <p role="alert" className="text-sm text-bad">
          {error.message}
        </p>
      )}
      {data && data.length === 0 && (
        <p className="rounded-xl border border-dashed border-line p-8 text-center text-sm text-muted">
          No runs yet. <Link href="/" className="text-accent hover:underline">Ask a question</Link>.
        </p>
      )}
      {data && data.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-line bg-surface shadow-sm">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="bg-surface-2 text-xs uppercase tracking-wide text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Question</th>
                <th className="px-4 py-2 font-medium">Status</th>
                <th className="px-4 py-2 font-medium">Time</th>
                <th className="px-4 py-2 text-right font-medium">LLM calls</th>
                <th className="px-4 py-2 text-right font-medium">Tokens</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {data.map((r) => (
                <tr key={r.run_id} className="hover:bg-surface-2">
                  <td className="max-w-md px-4 py-2.5">
                    <Link
                      href={`/runs/${encodeURIComponent(r.run_id)}`}
                      className="line-clamp-2 font-medium hover:text-accent"
                    >
                      {r.question}
                    </Link>
                  </td>
                  <td className="px-4 py-2.5">
                    <StatusBadge status={r.status} />
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-muted">
                    {fmtDate(r.created_at)}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{r.totals.llm_calls}</td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right tabular-nums">
                    {fmtTokens(r.totals.input_tokens + r.totals.output_tokens)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
