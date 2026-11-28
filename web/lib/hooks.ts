"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { subscribeRun } from "./api";
import type { Brief, ExperimentRecord, ResearchPlan, Step } from "./types";

export interface FetchState<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
  reload: () => void;
}

/** Fetch on mount and whenever `key` changes or `reload()` is called. */
export function useFetch<T>(fetcher: () => Promise<T>, key: string = ""): FetchState<T> {
  const [state, setState] = useState<{ data: T | null; error: Error | null; done: boolean }>({
    data: null,
    error: null,
    done: false,
  });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    fetcher().then(
      (data) => !cancelled && setState({ data, error: null, done: true }),
      (error) => !cancelled && setState({ data: null, error, done: true }),
    );
    return () => {
      cancelled = true;
    };
    // fetcher is a fresh closure each render; key identifies it
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data: state.data, error: state.error, loading: !state.done, reload };
}

export type StreamPhase = "idle" | "live" | "done" | "error";

export interface RunStream {
  steps: Step[];
  brief: Brief | null;
  plan: ResearchPlan | null;
  experiment: ExperimentRecord | null;
  phase: StreamPhase;
  error: string | null;
  elapsedMs: number;
  start: (runId: string) => void;
  reset: () => void;
}

export function useRunStream(): RunStream {
  const [steps, setSteps] = useState<Step[]>([]);
  const [brief, setBrief] = useState<Brief | null>(null);
  const [plan, setPlan] = useState<ResearchPlan | null>(null);
  const [experiment, setExperiment] = useState<ExperimentRecord | null>(null);
  const [phase, setPhase] = useState<StreamPhase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const unsub = useRef<(() => void) | null>(null);
  const t0 = useRef(0);

  useEffect(() => () => unsub.current?.(), []);

  useEffect(() => {
    if (phase !== "live") return;
    const id = setInterval(() => setElapsedMs(Date.now() - t0.current), 100);
    return () => clearInterval(id);
  }, [phase]);

  const reset = useCallback(() => {
    unsub.current?.();
    unsub.current = null;
    setSteps([]);
    setBrief(null);
    setPlan(null);
    setExperiment(null);
    setError(null);
    setElapsedMs(0);
    setPhase("idle");
  }, []);

  const start = useCallback((runId: string) => {
    unsub.current?.();
    setSteps([]);
    setBrief(null);
    setPlan(null);
    setExperiment(null);
    setError(null);
    setElapsedMs(0);
    setPhase("live");
    t0.current = Date.now();
    unsub.current = subscribeRun(runId, {
      onStep: (s) =>
        setSteps((prev) => (prev.some((p) => p.idx === s.idx) ? prev : [...prev, s])),
      onBrief: setBrief,
      onPlan: setPlan,
      onExperiment: setExperiment,
      onError: (m) => {
        setError(m);
        setPhase("error");
      },
      onDone: () => {
        setElapsedMs(Date.now() - t0.current);
        setPhase((p) => (p === "error" ? p : "done"));
      },
    });
  }, []);

  return { steps, brief, plan, experiment, phase, error, elapsedMs, start, reset };
}
