"use client";

import Link from "next/link";
import { use } from "react";
import PlanView from "@/components/PlanView";
import { getPlan, getPlanSteps } from "@/lib/api";
import { fmtDate } from "@/lib/format";
import { useFetch } from "@/lib/hooks";

export default function PlanPage({ params }: PageProps<"/plans/[id]">) {
  const { id: raw } = use(params);
  const id = decodeURIComponent(raw);
  const { data, error, loading } = useFetch(async () => {
    const plan = await getPlan(id);
    return { plan, steps: await getPlanSteps(plan) };
  }, id);

  if (loading) return <p className="text-sm text-muted">Loading...</p>;
  if (error || !data) {
    return (
      <div className="space-y-2">
        <p role="alert" className="text-sm text-bad">
          {error?.message ?? "Plan not found"}
        </p>
        <Link href="/plans" className="text-sm text-accent hover:underline">
          Back to plans
        </Link>
      </div>
    );
  }

  const { plan, steps } = data;
  return (
    <PlanView
      goal={plan.goal}
      steps={steps}
      plan={plan}
      live={false}
      meta={
        <div className="mb-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
          <Link href="/plans" className="hover:text-foreground">
            &larr; All plans
          </Link>
          <span aria-hidden>·</span>
          <span>{fmtDate(plan.created_at)}</span>
          <span aria-hidden>·</span>
          <span className="font-mono">{plan.plan_id}</span>
        </div>
      }
    />
  );
}
