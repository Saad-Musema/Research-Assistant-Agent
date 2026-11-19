"use client";

import { useMemo } from "react";
import { getPlan, getPlanRun } from "@/lib/api";
import { DocsProvider } from "@/lib/docs";
import { fmtDate } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { methodsRows } from "@/lib/methods";
import { noveltyView, planReferenceList, planReferences } from "@/lib/plan-model";
import { applyLabels } from "@/lib/references";
import type { Direction, ResearchPlan } from "@/lib/types";
import { MethodsTable, PrintBar, ReferenceList, Section, useAutoPrint } from "./PrintParts";

const LISTS: [string, keyof Pick<Direction, "baselines" | "metrics" | "ablations" | "confounds">][] = [
  ["Baselines", "baselines"],
  ["Metrics", "metrics"],
  ["Ablations", "ablations"],
  ["Confounds", "confounds"],
];

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="mt-2.5 text-sm leading-relaxed">
      <h3 className="eyebrow mb-0.5">{label}</h3>
      <p>{children}</p>
    </div>
  );
}

function PlanBody({ plan, methods }: { plan: ResearchPlan; methods: [string, string][] | null }) {
  const references = useMemo(() => planReferenceList(plan), [plan]);
  const numbers = useMemo(() => planReferences(plan), [plan]);
  const text = (s: string) => applyLabels(s, references, plan.evidence);
  const eidLabel = (eids: string[]) =>
    [...new Set(eids.map((e) => text(`[${e}]`)))].join(" ");
  const approved = plan.directions.filter((d) => d.status === "approved").length;
  const rejected = plan.directions.filter((d) => d.status === "rejected").length;

  return (
    <>
      <header>
        <p className="mb-1.5 text-xs text-muted">
          Research Crew · {fmtDate(plan.created_at)} · <span className="font-mono">{plan.plan_id}</span>
        </p>
        <h1 className="text-balance text-2xl font-semibold leading-snug tracking-tight">
          Research plan: {plan.goal}
        </h1>
        <p className="mt-2 text-[13px] text-muted">
          {plan.directions.length} directions · {approved} approved · {rejected} rejected
        </p>
        {plan.degraded_reason && (
          <p className="mt-3 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-sm text-warn">
            Degraded: {plan.degraded_reason}
          </p>
        )}
      </header>

      {plan.directions.map((d, i) => {
        const nv = noveltyView(d, numbers, plan.evidence);
        return (
          <Section key={d.id} title={`${i + 1}. ${d.title}`} aside={d.status}>
            <p className="text-sm leading-relaxed">{text(d.summary)}</p>
            <Field label="Hypothesis">{text(d.hypothesis)}</Field>
            <Field label="Falsifying experiment">{text(d.falsifying_experiment)}</Field>
            <Field label="Smallest experiment">{text(d.smallest_experiment)}</Field>
            {LISTS.map(([label, key]) =>
              d[key].length > 0 ? (
                <div key={key} className="mt-2.5 text-sm leading-relaxed">
                  <h3 className="eyebrow mb-0.5">{label}</h3>
                  <ul className="list-disc space-y-0.5 pl-5">
                    {d[key].map((x, j) => (
                      <li key={j}>{text(x)}</li>
                    ))}
                  </ul>
                </div>
              ) : null,
            )}
            {d.eids.length > 0 && <Field label="Evidence">{eidLabel(d.eids)}</Field>}
            <Field label="Novelty">
              <span className="font-semibold">{nv ? nv.label : "Novelty not checked"}</span>
              {nv?.reason && <span className="mt-0.5 block text-muted">{text(nv.reason)}</span>}
            </Field>
            {d.prior_work.length > 0 && (
              <ul className="mt-1.5 list-disc space-y-0.5 pl-5 text-sm leading-relaxed">
                {d.prior_work.map((p) => (
                  <li key={p.doc_id}>
                    {p.title} {eidLabel(p.eids.slice(0, 1))}: {text(p.how_it_differs)}
                  </li>
                ))}
              </ul>
            )}
            {d.note && <Field label="Note">{d.note}</Field>}
          </Section>
        );
      })}

      <ReferenceList references={references} />
      {methods && <MethodsTable rows={methods} />}
    </>
  );
}

function Body({ planId }: { planId: string }) {
  const { data, error, loading } = useFetch(async () => {
    const plan = await getPlan(planId);
    return { plan, run: await getPlanRun(plan) };
  }, planId);
  useAutoPrint(!!data);

  if (loading) return <p className="text-sm text-muted">Loading...</p>;
  if (error || !data) {
    return (
      <p role="alert" className="text-sm text-bad">
        {error?.message ?? "Plan not found"}
      </p>
    );
  }
  // A plan run has no claim check, so that row is left out.
  const methods = data.run ? methodsRows(data.run, null).filter(([k]) => k !== "Claims supported") : null;
  return (
    <>
      <PrintBar backHref={`/plans/${encodeURIComponent(planId)}`} backLabel="Back to plan" />
      <PlanBody plan={data.plan} methods={methods} />
    </>
  );
}

export default function PlanPrintView({ planId }: { planId: string }) {
  return (
    <DocsProvider>
      <article className="print-sheet mx-auto max-w-[820px] rounded-2xl border border-line bg-surface p-6 md:p-10 print:border-0 print:p-0">
        <Body planId={planId} />
      </article>
    </DocsProvider>
  );
}
