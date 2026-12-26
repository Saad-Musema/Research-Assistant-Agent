"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import VerdictBadge from "@/components/VerdictBadge";
import { getPlan, listExperiments } from "@/lib/api";
import { verdictView } from "@/lib/experiment-model";
import { fmtDate, fmtRelative } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { ResearchPlan } from "@/lib/types";

async function loadRows() {
  const items = await listExperiments();
  const plans = new Map<string, ResearchPlan>();
  await Promise.all(
    [...new Set(items.map((i) => i.plan_id))].map(async (id) => {
      try {
        plans.set(id, await getPlan(id));
      } catch {
        /* the plan may have been removed; the id is shown instead */
      }
    }),
  );
  return items.map((i) => ({
    ...i,
    title: plans.get(i.plan_id)?.directions.find((d) => d.id === i.direction_id)?.title ?? null,
  }));
}

export default function ExperimentsPage() {
  const { data, error, loading } = useFetch(loadRows);
  const router = useRouter();

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Experiments</h1>
        <p className="mt-1 text-sm text-muted">
          Small continual-learning runs of approved directions, each judged against its hypothesis. Open one to see
          the numbers and the code.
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
          No experiments yet. Approve a direction in a{" "}
          <Link href="/plans" className="text-accent hover:underline">
            research plan
          </Link>{" "}
          and run it.
        </p>
      )}
      {data && data.length > 0 && (
        <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="px-5 py-3 font-medium">Direction</th>
                <th className="px-3 py-3 font-medium">Outcome</th>
                <th className="px-5 py-3 font-medium">When</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {data.map((e) => {
                const href = `/experiments/${encodeURIComponent(e.experiment_id)}`;
                return (
                  <tr
                    key={e.experiment_id}
                    onClick={() => router.push(href)}
                    className="cursor-pointer transition-colors hover:bg-surface-2"
                  >
                    <td className="max-w-md px-5 py-3.5">
                      <Link href={href} className="line-clamp-2 font-medium leading-snug hover:text-accent">
                        {e.title ?? `Direction ${e.direction_id}`}
                      </Link>
                      <span className="mt-0.5 block font-mono text-xs text-muted">{e.experiment_id}</span>
                    </td>
                    <td className="px-3 py-3.5">
                      <VerdictBadge view={verdictView({ status: e.status, verdict: e.verdict, reason: null })} compact />
                    </td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-muted" title={fmtDate(e.created_at)}>
                      {fmtRelative(e.created_at)}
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
