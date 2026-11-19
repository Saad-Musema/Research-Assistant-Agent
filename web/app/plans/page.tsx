"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { listPlans } from "@/lib/api";
import { fmtDate, fmtRelative } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { PlanSummary } from "@/lib/types";

function Review({ p }: { p: PlanSummary }) {
  const draft = Math.max(0, p.n_directions - p.approved - p.rejected);
  const pct = (n: number) => (p.n_directions ? `${(n / p.n_directions) * 100}%` : "0%");
  return (
    <div className="flex items-center gap-3">
      <div
        role="img"
        aria-label={`${p.approved} approved, ${p.rejected} rejected, ${draft} still draft`}
        className="flex h-1.5 w-24 overflow-hidden rounded-full bg-line"
      >
        <span className="bg-ok" style={{ width: pct(p.approved) }} />
        <span className="bg-bad/70" style={{ width: pct(p.rejected) }} />
      </div>
      <span className="whitespace-nowrap text-xs tabular-nums text-muted">
        {p.approved} approved · {p.rejected} rejected · {draft} draft
      </span>
    </div>
  );
}

export default function PlansPage() {
  const { data, error, loading } = useFetch(listPlans);
  const router = useRouter();

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Research plans</h1>
        <p className="mt-1 text-sm text-muted">
          Evidence-grounded directions, each checked against the closest prior work. Open one to approve or reject.
        </p>
      </div>

      {loading && (
        <div className="space-y-2" aria-hidden>
          {[0, 1].map((i) => (
            <div key={i} className="skeleton h-16 w-full" />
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
          No plans yet.{" "}
          <Link href="/?mode=plan" className="text-accent hover:underline">
            Draft a research plan
          </Link>
          .
        </p>
      )}
      {data && data.length > 0 && (
        <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="px-5 py-3 font-medium">Goal</th>
                <th className="px-3 py-3 text-right font-medium">Directions</th>
                <th className="px-3 py-3 font-medium">Review</th>
                <th className="px-5 py-3 font-medium">When</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {data.map((p) => {
                const href = `/plans/${encodeURIComponent(p.plan_id)}`;
                return (
                  <tr
                    key={p.plan_id}
                    onClick={() => router.push(href)}
                    className="cursor-pointer transition-colors hover:bg-surface-2"
                  >
                    <td className="max-w-md px-5 py-3.5">
                      <Link href={href} className="line-clamp-2 font-medium leading-snug hover:text-accent">
                        {p.goal}
                      </Link>
                    </td>
                    <td className="px-3 py-3.5 text-right tabular-nums text-muted">{p.n_directions}</td>
                    <td className="px-3 py-3.5">
                      <Review p={p} />
                    </td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-muted" title={fmtDate(p.created_at)}>
                      {fmtRelative(p.created_at)}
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
