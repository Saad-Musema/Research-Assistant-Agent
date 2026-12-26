"use client";

import { useMemo, useState } from "react";
import {
  BACKEND_LABEL,
  BENCHMARK_LABEL,
  METRICS,
  METRIC_LABEL,
  citedAs,
  conditionMeans,
  fmtFixed,
  fmtSigned,
  meanMatrix,
  seedCount,
  stripCaveat,
  verdictView,
  type MetricKey,
} from "@/lib/experiment-model";
import { fmtMs, fmtTokens } from "@/lib/format";
import { deriveExperimentStages, groupTasks, runMetrics } from "@/lib/run-model";
import type { Condition, ExperimentDetail, ExperimentSpec, ExperimentStatus, Step } from "@/lib/types";
import AccuracyHeatmap, { HeatmapLegend } from "./AccuracyHeatmap";
import ActivityFeed from "./ActivityFeed";
import StageTracker from "./StageTracker";
import TraceDrawer from "./TraceDrawer";
import VerdictBadge from "./VerdictBadge";

const CARD = "step-in rounded-2xl border border-line bg-surface p-5 md:p-6";

function Section({ title, aside, children }: { title: string; aside?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section aria-label={title} className={CARD}>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="eyebrow">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

function paramText(c: Condition): string {
  return Object.entries(c.params)
    .map(([k, v]) => `${k} ${String(v)}`)
    .join(" · ");
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="mt-0.5 text-[13px] font-medium tabular-nums">{children}</dd>
    </div>
  );
}

function Setup({ spec, seeds, fixes }: { spec: ExperimentSpec; seeds: number; fixes: number }) {
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3 md:grid-cols-6">
      <Fact label="Benchmark">
        {BENCHMARK_LABEL[spec.benchmark]}, {spec.n_tasks} tasks
      </Fact>
      <Fact label="Backend">{BACKEND_LABEL[spec.backend]}</Fact>
      <Fact label="Training">
        {spec.epochs_per_task} epoch{spec.epochs_per_task === 1 ? "" : "s"}, batch {spec.batch_size}
      </Fact>
      <Fact label="Primary metric">
        {METRIC_LABEL[spec.primary_metric]}, {spec.expected_direction} expected
      </Fact>
      <Fact label="Seeds">{seeds}</Fact>
      <Fact label="Fix attempts">{fixes}</Fact>
    </dl>
  );
}

function ConditionTable({ record }: { record: ExperimentDetail }) {
  const { spec, summary, results } = record;
  const primary = spec.primary_metric;
  const others = METRICS.filter((m) => m !== primary);
  const sign = spec.expected_direction === "higher" ? 1 : -1;
  const byName = new Map(summary.map((s) => [s.name, s]));
  return (
    <div className="-mx-1 overflow-x-auto px-1">
      <table className="w-full min-w-[560px] text-left text-sm">
        <caption className="sr-only">Per-condition results over seeds</caption>
        <thead className="text-xs text-muted">
          <tr className="border-b border-line">
            <th scope="col" className="py-2 pr-3 font-medium">
              Condition
            </th>
            <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
              {METRIC_LABEL[primary]} mean ± std
            </th>
            <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
              vs baseline
            </th>
            <th scope="col" className="px-3 py-2 font-medium">
              Clear?
            </th>
            {others.map((m) => (
              <th key={m} scope="col" className="px-3 py-2 text-right font-medium">
                {METRIC_LABEL[m]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {spec.conditions.map((c) => {
            const s = byName.get(c.name);
            const means = conditionMeans(results, c.name);
            const good = s?.diff_vs_baseline != null && s.diff_vs_baseline * sign > 0;
            return (
              <tr key={c.name}>
                <th scope="row" className="py-3 pr-3 align-top font-normal">
                  <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="font-mono text-[13px] font-medium">{c.name}</span>
                    {c.is_baseline && (
                      <span className="rounded bg-surface-2 px-1.5 py-px text-[11px] font-medium text-muted">
                        baseline
                      </span>
                    )}
                  </span>
                  <span className="mt-0.5 block font-mono text-[11.5px] text-muted">{paramText(c)}</span>
                </th>
                <td className="whitespace-nowrap px-3 py-3 text-right align-top tabular-nums">
                  {s ? (
                    <>
                      <span className="font-semibold">{fmtFixed(s.mean)}</span>
                      <span className="text-muted"> ± {fmtFixed(s.std)}</span>
                    </>
                  ) : (
                    <span className="text-muted">-</span>
                  )}
                </td>
                <td
                  className={`px-3 py-3 text-right align-top tabular-nums ${
                    s?.clear ? (good ? "font-medium text-ok" : "font-medium text-bad") : "text-muted"
                  }`}
                >
                  {c.is_baseline ? <span className="text-muted">-</span> : fmtSigned(s?.diff_vs_baseline)}
                </td>
                <td className="px-3 py-3 align-top text-[13px]">
                  {c.is_baseline || !s ? (
                    <span className="text-muted">-</span>
                  ) : s.clear ? (
                    <span className="font-medium">
                      <span aria-hidden>✓ </span>Yes
                    </span>
                  ) : (
                    <span className="text-muted">No</span>
                  )}
                  {s?.note && <span className="mt-1 block text-[12px] text-warn">{s.note}</span>}
                </td>
                {others.map((m: MetricKey) => (
                  <td key={m} className="px-3 py-3 text-right align-top tabular-nums text-muted">
                    {fmtFixed(means[m])}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-3 text-xs leading-relaxed text-muted">
        Std is the sample standard deviation over seeds. A difference is clear when it exceeds twice the larger
        standard deviation of the two conditions. For forgetting and backward transfer, a variant only counts if
        its final and learning accuracy stay within 0.05 of the baseline.
      </p>
    </div>
  );
}

function SeedTable({ record }: { record: ExperimentDetail }) {
  const [open, setOpen] = useState(false);
  const rows = record.results;
  if (!rows.length) return null;
  const failures = rows.reduce((a, r) => a + r.check_failures.length, 0);
  return (
    <div className="mt-5 border-t border-line pt-3">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1 text-xs font-medium text-muted hover:text-foreground"
      >
        <span aria-hidden className={`inline-block transition-transform ${open ? "rotate-90" : ""}`}>
          ▸
        </span>
        {open ? "Hide" : "Show"} every run ({rows.length})
        {failures > 0 && <span className="ml-1 text-warn">{failures} check failures</span>}
      </button>
      {open && (
        <div className="step-in mt-2 overflow-x-auto">
          <table className="w-full min-w-[520px] text-left text-[13px]">
            <caption className="sr-only">Every seed run</caption>
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th scope="col" className="py-1.5 pr-3 font-medium">Condition</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">Seed</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">ACC</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">BWT</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">Forgetting</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">Params</th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/70 tabular-nums">
              {rows.map((r) => (
                <tr key={`${r.condition}-${r.seed}`}>
                  <th scope="row" className="py-1.5 pr-3 font-mono text-[12.5px] font-normal">{r.condition}</th>
                  <td className="px-3 py-1.5 text-right text-muted">{r.seed}</td>
                  <td className="px-3 py-1.5 text-right">{fmtFixed(r.acc, 4)}</td>
                  <td className="px-3 py-1.5 text-right">{fmtFixed(r.bwt, 4)}</td>
                  <td className="px-3 py-1.5 text-right">{fmtFixed(r.forgetting, 4)}</td>
                  <td className="px-3 py-1.5 text-right text-muted">{r.params?.toLocaleString("en-US") ?? "-"}</td>
                  <td className="px-3 py-1.5 text-right text-muted">
                    {r.seconds == null ? "-" : fmtMs(r.seconds * 1000)}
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

// ---- Code view ----------------------------------------------------------------------------

interface CodeLine {
  text: string;
  kind: "agent" | "fixed" | "elide" | "label";
  /** Source line number; elisions and labels have none. */
  no: number | null;
}

const REGION_ORDER = ["model", "train_task"] as const;
const ELISION: Record<string, string> = {
  before: "fixed harness: data loading, learner class, evaluation",
  between: "fixed harness: learner class wiring",
  after: "fixed harness: task loop, accuracy matrix, metrics",
};

function codeLines(code: NonNullable<ExperimentDetail["code"]>): CodeLine[] {
  const lines: CodeLine[] = [];
  let no = 0;
  const push = (text: string, kind: CodeLine["kind"]) =>
    lines.push({ text, kind, no: kind === "elide" || kind === "label" ? null : ++no });
  push(ELISION.before, "elide");
  REGION_ORDER.forEach((name, i) => {
    const body = code[name];
    if (body == null) return;
    push(`# --- AGENT: ${name} ---`, "fixed");
    push(`Written by the Experimenter · ${name}`, "label");
    for (const l of body.replace(/\n+$/, "").split("\n")) push(l, "agent");
    push(`# --- AGENT: ${name} end ---`, "fixed");
    push(i === 0 ? ELISION.between : ELISION.after, "elide");
  });
  return lines;
}

function CodeView({ record }: { record: ExperimentDetail }) {
  const code = record.code;
  const lines = useMemo(() => (code ? codeLines(code) : []), [code]);
  if (!code || lines.length <= 2) return null;
  return (
    <Section
      title="Generated code"
      aside={
        <span className="flex items-center gap-1.5 text-xs text-muted">
          <span aria-hidden className="h-2.5 w-2.5 rounded-sm bg-experimenter/60" />
          Written by the Experimenter
        </span>
      }
    >
      <div
        role="region"
        aria-label="Generated code, read only"
        tabIndex={0}
        className="thin-scroll overflow-x-auto rounded-xl border border-line bg-background py-2 font-mono text-[12.5px] leading-[1.6]"
      >
        <div className="min-w-max">
          {lines.map((l, i) => {
            if (l.kind === "label")
              return (
                <div
                  key={i}
                  className="border-l-2 border-experimenter bg-experimenter/[0.16] py-0.5 pl-10 font-sans text-[11px] font-medium text-experimenter"
                >
                  {l.text}
                </div>
              );
            return (
              <div
                key={i}
                className={`flex ${
                  l.kind === "agent" ? "border-l-2 border-experimenter bg-experimenter/[0.08]" : "border-l-2 border-transparent"
                }`}
              >
                <span
                  aria-hidden
                  className="w-10 shrink-0 select-none pr-3 text-right tabular-nums text-muted/60"
                >
                  {l.no ?? "⋯"}
                </span>
                <span
                  className={`whitespace-pre pr-6 ${
                    l.kind === "agent" ? "" : l.kind === "elide" ? "font-sans text-[12px] italic text-muted/80" : "text-muted"
                  }`}
                >
                  {l.text || " "}
                </span>
              </div>
            );
          })}
        </div>
      </div>
      <p className="mt-3 font-mono text-[11.5px] text-muted">
        code {record.code_hash} <span aria-hidden>·</span> env {record.lock_hash}
      </p>
    </Section>
  );
}

function LogTail({ text }: { text: string }) {
  return (
    <Section title="Sandbox log">
      <pre
        tabIndex={0}
        aria-label="Last lines of the sandbox log"
        className="thin-scroll max-h-64 overflow-auto rounded-xl border border-line bg-background p-3.5 font-mono text-[12px] leading-relaxed text-muted"
      >
        {text.trimEnd()}
      </pre>
    </Section>
  );
}

// ---- Result card --------------------------------------------------------------------------

/** Everything an experiment produced: verdict, numbers, accuracy matrices, code and log. */
export default function ExperimentPanel({ record }: { record: ExperimentDetail }) {
  const view = verdictView(record);
  const seeds = seedCount(record);
  const text = record.verdict_text ? stripCaveat(record.verdict_text) : null;
  const ingested = record.status === "done";
  const matrices = record.spec.conditions
    .map((c) => ({ c, m: meanMatrix(record.results, c.name) }))
    .filter((x): x is { c: Condition; m: number[][] } => x.m !== null);

  return (
    <div className="space-y-4">
      <section aria-label="Verdict" data-verdict={view.key} className={CARD}>
        <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
          <VerdictBadge view={view} seeds={seeds} large />
          {ingested && (
            <p className="text-xs text-muted">
              Cited as{" "}
              <code className="rounded bg-surface-2 px-1.5 py-0.5 font-mono text-[12px] text-foreground">
                {citedAs(record)}
              </code>
            </p>
          )}
        </div>
        {text && <p className="mt-4 max-w-3xl text-[15px] leading-relaxed">{text}</p>}
        {record.code_matches_hypothesis === false && (
          <p role="status" className="mt-3 rounded-xl border border-warn/30 bg-warn/10 px-3.5 py-2 text-[13px] text-warn">
            The Results Critic found that the code does not test the stated hypothesis. Read the numbers with care.
          </p>
        )}
        <div className="mt-5 border-t border-line pt-4">
          <Setup spec={record.spec} seeds={seeds} fixes={record.fix_attempts} />
          <p className="mt-4 max-w-3xl text-[13px] leading-relaxed text-muted">{record.spec.rationale}</p>
        </div>
      </section>

      {record.summary.length > 0 && (
        <Section title="Conditions">
          <ConditionTable record={record} />
        </Section>
      )}

      {matrices.length > 0 && (
        <Section title="Accuracy matrices" aside={<HeatmapLegend />}>
          <p className="mb-4 max-w-2xl text-[13px] leading-relaxed text-muted">
            Each row is the accuracy on every task right after training task i, averaged over {seeds} seeds.
            Cells that fade to the left of the diagonal show what was forgotten.
          </p>
          <div className="grid gap-x-6 gap-y-6 [grid-template-columns:repeat(auto-fit,minmax(15.5rem,1fr))]">
            {matrices.map(({ c, m }) => {
              const means = conditionMeans(record.results, c.name);
              return (
                <AccuracyHeatmap
                  key={c.name}
                  matrix={m}
                  title={c.name}
                  note={`ACC ${fmtFixed(means.acc, 2)} · BWT ${fmtFixed(means.bwt, 2)}`}
                />
              );
            })}
          </div>
          <SeedTable record={record} />
        </Section>
      )}

      <CodeView record={record} />
      {record.log_tail && <LogTail text={record.log_tail} />}
    </div>
  );
}

// ---- Page shell ---------------------------------------------------------------------------

const WORKING_ON: Record<string, string> = {
  write: "Writing the experiment code…",
  smoke: "Smoke-testing every condition…",
  fix: "Fixing the code…",
  run: "Running every condition and seed…",
  judge: "Judging the results…",
  done: "Finishing up…",
};

const LIVE_STATUS: Record<string, ExperimentStatus> = {
  write: "writing",
  smoke: "smoke",
  fix: "fixing",
  run: "running",
  judge: "judging",
};

function ExperimentSkeleton({ stage }: { stage: string }) {
  return (
    <section aria-label="Experiment (in progress)" className="step-in rounded-2xl border border-line bg-surface p-5 md:p-6">
      <div className="mb-5 flex items-center gap-2.5">
        <span className="ring-pulse h-2 w-2 rounded-full bg-accent" />
        <p className="text-sm font-medium">{stage}</p>
      </div>
      <div className="space-y-3" aria-hidden>
        <div className="skeleton h-4 w-3/12" />
        <div className="skeleton h-3.5 w-11/12" />
        <div className="skeleton h-3.5 w-9/12" />
        <div className="skeleton mt-6 h-28 w-full" />
        <div className="skeleton h-3.5 w-10/12" />
        <div className="skeleton h-3.5 w-7/12" />
      </div>
    </section>
  );
}

/** A finished or running experiment: stage tracker, result card and the crew's activity. */
export function ExperimentView({
  title,
  hypothesis,
  record,
  steps,
  live,
  elapsedMs,
  error,
  meta,
  actions,
}: {
  title: string;
  hypothesis?: string | null;
  record: ExperimentDetail | null;
  steps: Step[];
  live: boolean;
  elapsedMs?: number;
  error?: string | null;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
}) {
  const [trace, setTrace] = useState(false);
  const tasks = useMemo(() => groupTasks(steps).tasks, [steps]);
  const progress = useMemo(() => deriveExperimentStages(steps, live), [steps, live]);
  const m = useMemo(() => runMetrics(steps), [steps]);
  const hasFeed = steps.length > 0 || live;
  const stageKey = progress.current ?? "write";
  const badge = record
    ? verdictView(record)
    : error
      ? verdictView({ status: "failed", verdict: null, reason: null })
      : live
        ? verdictView({ status: LIVE_STATUS[stageKey] ?? "writing", verdict: null, reason: null })
        : null;

  return (
    <>
      <div className="space-y-5">
        <header className="flex flex-wrap items-start gap-x-6 gap-y-3">
          <div className="min-w-0 flex-1 basis-[420px]">
            {meta}
            <h1 className="text-balance text-[22px] font-semibold leading-snug tracking-tight md:text-2xl">{title}</h1>
            <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[13px] text-muted">
              {badge && <VerdictBadge view={badge} compact />}
              {record && (
                <>
                  <span>{BENCHMARK_LABEL[record.spec.benchmark]}</span>
                  <span aria-hidden>·</span>
                  <span>{BACKEND_LABEL[record.spec.backend]}</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{record.spec.conditions.length} conditions</span>
                </>
              )}
              {steps.length > 0 && (
                <>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{fmtMs(elapsedMs ?? m.elapsedMs)}</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{m.llmCalls} LLM calls</span>
                  <span aria-hidden>·</span>
                  <span className="tabular-nums">{fmtTokens(m.tokens)} tokens</span>
                </>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2 print:hidden">
            {actions}
            <button
              type="button"
              onClick={() => setTrace(true)}
              disabled={steps.length === 0}
              className="rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium transition-colors hover:bg-surface-2 disabled:opacity-40"
            >
              Developer view
            </button>
          </div>
        </header>

        {hasFeed && (
          <div className="print:hidden">
            <StageTracker progress={progress} />
          </div>
        )}

        {error && (
          <p role="alert" className="rounded-xl border border-bad/30 bg-bad/10 px-4 py-3 text-sm text-bad">
            Experiment failed: {error}
          </p>
        )}

        <div className={hasFeed ? "grid gap-8 desk:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]" : "max-w-4xl"}>
          <div className="min-w-0 space-y-4">
            {hypothesis && (
              <div className="rounded-xl border-l-2 border-accent/60 bg-accent/[0.06] px-4 py-3">
                <h2 className="eyebrow mb-1.5">Hypothesis</h2>
                <p className="text-[14px] leading-relaxed">{hypothesis}</p>
              </div>
            )}
            {record ? (
              <ExperimentPanel record={record} />
            ) : live ? (
              <ExperimentSkeleton stage={WORKING_ON[stageKey]} />
            ) : (
              <p className="rounded-2xl border border-dashed border-line-strong p-8 text-center text-sm text-muted">
                This run produced no result{error ? "." : " (it may have failed)."}
              </p>
            )}
          </div>
          {hasFeed && (
            <div className="desk:sticky desk:top-[4.5rem] desk:self-start print:hidden">
              <ActivityFeed tasks={tasks} live={live} />
            </div>
          )}
        </div>
      </div>
      {trace && <TraceDrawer steps={steps} onClose={() => setTrace(false)} />}
    </>
  );
}
