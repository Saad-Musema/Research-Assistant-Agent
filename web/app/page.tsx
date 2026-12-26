"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import PlanView from "@/components/PlanView";
import RunView from "@/components/RunView";
import Toast, { useToast } from "@/components/Toast";
import { ApiError, ask, getHealth, planGoal } from "@/lib/api";
import { AGENT_STYLE, AgentDot, CREW } from "@/lib/agents";
import { useRunStream } from "@/lib/hooks";

// Demo questions from the eval set (eval/datasets/demo.yaml).
const SUGGESTED = [
  { id: "pc-cl-combined", text: "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?" },
  { id: "ewc-vs-si", text: "Compare how EWC and Synaptic Intelligence compute parameter importance." },
  { id: "crag-actions", text: "What actions can the retrieval evaluator in Corrective RAG trigger?" },
  { id: "neg-mamba", text: "How does the Mamba selective state space model make its parameters input-dependent?" },
];

const PLAN_SUGGESTED = [
  "Propose research directions that use predictive coding to reduce catastrophic forgetting in continual learning",
  "Find testable ways to make continual learning less dependent on known task boundaries",
  "What follow-up experiments would show whether Hopfield-style associative memory can replace replay buffers?",
];

type Mode = "ask" | "plan";

function ModeSwitch({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  const items: { id: Mode; label: string }[] = [
    { id: "ask", label: "Brief" },
    { id: "plan", label: "Research plan" },
  ];
  return (
    <div
      role="radiogroup"
      aria-label="Output"
      className="mx-auto mt-6 inline-flex rounded-xl border border-line bg-surface p-1"
    >
      {items.map((it) => (
        <button
          key={it.id}
          type="button"
          role="radio"
          aria-checked={mode === it.id}
          onClick={() => onChange(it.id)}
          className={`rounded-lg px-4 py-1.5 text-sm font-medium transition-colors ${
            mode === it.id ? "bg-accent text-accent-fg" : "text-muted hover:text-foreground"
          }`}
        >
          {it.label}
        </button>
      ))}
    </div>
  );
}

function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  hint: string;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${checked ? "bg-accent" : "bg-line-strong"}`}
      >
        <span
          className={`absolute left-0.5 top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform ${
            checked ? "translate-x-4" : ""
          }`}
        />
      </button>
      <span className="text-sm">
        <span className="font-medium">{label}</span>
        <span className="ml-2 hidden text-muted sm:inline">{hint}</span>
      </span>
    </label>
  );
}

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState("");
  const [arxiv, setArxiv] = useState(true);
  const [mode, setMode] = useState<Mode>("ask");
  const [runKind, setRunKind] = useState<Mode>("ask");
  const [submitting, setSubmitting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const stream = useRunStream();
  const toast = useToast();
  const router = useRouter();

  const live = submitting || stream.phase === "live";
  const started = stream.phase !== "idle";

  // Rejoin a run that is still going after navigating away or reloading.
  const { start } = stream;
  useEffect(() => {
    let cancelled = false;
    // /?mode=plan preselects planning; /?stream=<run>&goal=<text> follows a plan that was just started.
    const qs = new URLSearchParams(window.location.search);
    const followId = qs.get("stream");
    if (followId) {
      const t = setTimeout(() => {
        setMode("plan");
        setRunKind("plan");
        setAsked(qs.get("goal") ?? "");
        start(followId);
      }, 0);
      return () => clearTimeout(t);
    }
    const t = qs.get("mode") === "plan" ? setTimeout(() => setMode("plan"), 0) : undefined;
    getHealth().then(
      (h) => {
        if (!cancelled && h.active_run_id && h.active_kind === "experiment") {
          router.replace(`/experiments/${encodeURIComponent(h.active_experiment_id ?? "live")}?run=${encodeURIComponent(h.active_run_id)}`);
        } else if (!cancelled && h.active_run_id) {
          setNotice("A run is in progress. Showing it live.");
          const kind = h.active_kind === "plan" ? "plan" : "ask";
          setMode(kind);
          setRunKind(kind);
          start(h.active_run_id);
        }
      },
      () => {},
    );
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [start, router]);

  async function submit(e?: React.FormEvent, text?: string) {
    e?.preventDefault();
    const q = (text ?? question).trim();
    if (!q || live) return;
    setQuestion(q);
    setAsked(q);
    setSubmitting(true);
    setNotice(null);
    setRunKind(mode);
    try {
      const { run_id } = mode === "plan" ? await planGoal(q, arxiv) : await ask(q, arxiv);
      stream.start(run_id);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        const wanted = mode === "plan" ? "research plan" : "question";
        setNotice(`Another run is already in progress, so your ${wanted} was not started. Showing the running one.`);
        try {
          const h = await getHealth();
          if (h.active_run_id && h.active_kind === "experiment") {
            router.push(`/experiments/${encodeURIComponent(h.active_experiment_id ?? "live")}?run=${encodeURIComponent(h.active_run_id)}`);
          } else if (h.active_run_id) {
            const kind = h.active_kind === "plan" ? "plan" : "ask";
            setMode(kind);
            setRunKind(kind);
            stream.start(h.active_run_id);
          }
        } catch {
          /* leave the notice as is */
        }
      } else {
        toast.show(err instanceof Error ? err.message : "Could not start the run");
      }
    } finally {
      setSubmitting(false);
    }
  }

  if (started) {
    return (
      <>
        {notice && stream.phase !== "done" && (
          <p role="status" className="mb-4 rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-sm text-warn">
            {notice}
          </p>
        )}
        {runKind === "plan" ? (
          <PlanView
            goal={asked || stream.plan?.goal || "Research plan"}
            steps={stream.steps}
            plan={stream.plan}
            live={stream.phase === "live"}
            elapsedMs={stream.phase === "live" ? stream.elapsedMs : undefined}
            error={stream.error}
            actions={
              <button
                type="button"
                onClick={() => {
                  stream.reset();
                  setAsked("");
                  setQuestion("");
                  setNotice(null);
                }}
                disabled={stream.phase === "live"}
                className="rounded-lg bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-fg transition-opacity hover:opacity-90 disabled:opacity-40"
              >
                New plan
              </button>
            }
          />
        ) : (
        <RunView
          question={asked || stream.brief?.question || "Research run"}
          steps={stream.steps}
          brief={stream.brief}
          live={stream.phase === "live"}
          elapsedMs={stream.phase === "live" ? stream.elapsedMs : undefined}
          error={stream.error}
          actions={
            <button
              type="button"
              onClick={() => {
                stream.reset();
                setAsked("");
                setQuestion("");
                setNotice(null);
              }}
              disabled={stream.phase === "live"}
              className="rounded-lg bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-fg transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              New question
            </button>
          }
        />
        )}
        <Toast message={toast.message} onDismiss={toast.dismiss} />
      </>
    );
  }

  return (
    <div className="mx-auto max-w-3xl pt-2 md:pt-8">
      <div className="text-center">
        <h1 className="text-balance text-3xl font-semibold tracking-tight md:text-4xl">
          {mode === "plan" ? "What should you research next?" : "What do you want to know?"}
        </h1>
        <p className="mx-auto mt-3 max-w-xl text-[15px] leading-relaxed text-muted">
          {mode === "plan"
            ? "The crew proposes testable directions grounded in your papers, then checks each one against the closest prior work."
            : "Six agents plan, search your papers, write a cited brief, and a Critic checks every claim."}
        </p>
        <ModeSwitch mode={mode} onChange={setMode} />
      </div>

      <form
        onSubmit={(e) => submit(e)}
        className="mt-8 rounded-2xl border border-line bg-surface p-3 shadow-sm transition-shadow focus-within:border-accent/60 focus-within:shadow-md"
      >
        <label htmlFor="question" className="sr-only">
          {mode === "plan" ? "Research goal" : "Research question"}
        </label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void submit();
            }
          }}
          rows={3}
          autoFocus
          placeholder={mode === "plan" ? "Describe a research goal…" : "Ask a research question…"}
          className="w-full resize-none rounded-xl bg-transparent px-3 py-2.5 text-[17px] leading-relaxed placeholder:text-muted focus:outline-none"
        />
        <div className="flex flex-wrap items-center gap-3 border-t border-line px-1 pt-3">
          <Toggle
            checked={arxiv}
            onChange={setArxiv}
            label="Search arXiv"
            hint={
              mode === "plan"
                ? "also checks novelty against arXiv"
                : "lets the Scout fetch papers not in your library"
            }
          />
          <button
            type="submit"
            disabled={live || !question.trim()}
            className="ml-auto inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-2 text-sm font-semibold text-accent-fg transition-opacity enabled:hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {live ? "Starting…" : mode === "plan" ? "Draft the plan" : "Ask the crew"}
            <span aria-hidden>↵</span>
          </button>
        </div>
      </form>

      {notice && (
        <p role="status" className="mt-4 rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-sm text-warn">
          {notice}
        </p>
      )}

      <section aria-label="Suggested questions" className="mt-8">
        <h2 className="eyebrow mb-3 text-center">Try one of these</h2>
        <ul className="grid gap-2 sm:grid-cols-2">
          {(mode === "plan" ? PLAN_SUGGESTED.map((text, i) => ({ id: `plan-${i}`, text })) : SUGGESTED).map((s) => (
            <li key={s.id}>
              <button
                type="button"
                onClick={() => setQuestion(s.text)}
                className="h-full w-full rounded-xl border border-line bg-surface px-3.5 py-2.5 text-left text-[13px] leading-snug text-foreground/90 transition-colors hover:border-accent/50 hover:bg-surface-2"
              >
                {s.text}
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section aria-label="How it works" className="mt-14 border-t border-line pt-8">
        <h2 className="eyebrow mb-5 text-center">How it works</h2>
        <ol className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3">
          {CREW.map((a) => (
            <li key={a} className="flex gap-2.5">
              <AgentDot agent={a} className="mt-[7px] !h-2.5 !w-2.5" />
              <div>
                <p className="text-sm font-medium">{AGENT_STYLE[a].label}</p>
                <p className="text-[13px] leading-snug text-muted">{AGENT_STYLE[a].role}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <Toast message={toast.message} onDismiss={toast.dismiss} />
    </div>
  );
}
