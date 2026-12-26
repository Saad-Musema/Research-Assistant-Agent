import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from experiments_harness.parent import FULL_SEEDS

from research_agent.config import Settings
from research_agent.crew.base import Budget, BudgetExceeded
from research_agent.crew.plan_messages import Direction, ResearchPlan
from research_agent.experiments.experimenter import (
    MAX_EXPERIMENT_S,
    Experimenter,
    load_skeleton,
)
from research_agent.experiments.results_critic import (
    CAVEAT,
    ResultsCritic,
    fmt,
    summarise,
)
from research_agent.experiments.sandbox import Launcher, LaunchResult, Mode
from research_agent.experiments.spec import (
    ExperimentRecord,
    ExperimentSpec,
    ExperimentStatus,
    RunResultOut,
)
from research_agent.experiments.splice import SpliceError, splice
from research_agent.experiments.static_check import static_check
from research_agent.experiments.store import ExperimentStore, new_experiment_id
from research_agent.ingest.ingestor import Ingestor
from research_agent.llm.base import LLM, LLMError, ReplayMiss
from research_agent.plans.store import ExperimentOutcome, PlanStore
from research_agent.trace.recorder import RunRecorder

log = logging.getLogger(__name__)

MAX_LLM_CALLS = 8
MAX_FIXES = 2
SEEDS = len(FULL_SEEDS)
SMOKE_S_PER_CONDITION = 60.0
ESTIMATE_MARGIN = 1.2
UNCHECKED_TEXT = "not checked against the hypothesis: {}"
UNCHECKED_REASON = "not ingested: hypothesis check not run"
# a structured call is one call plus at most one repair
CALLS_PER_STEP = 2
JUDGE_RESERVE = CALLS_PER_STEP
REASON_CHARS = 600


class _Halt(Exception):
    def __init__(self, status: Literal["failed", "invalid"], reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass
class _State:
    record: ExperimentRecord
    exp_dir: Path
    recorder: RunRecorder
    budget: Budget
    experimenter: Experimenter
    critic: ResultsCritic
    direction: Direction
    regions: dict[str, str] = field(default_factory=dict)
    smoke_seconds: dict[str, float] = field(default_factory=dict)
    backend_hint: str | None = None


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def _placeholder_spec() -> ExperimentSpec:
    return ExperimentSpec.model_validate(
        {
            "backend": "torch", "benchmark": "split_mnist", "n_tasks": 5, "epochs_per_task": 1,
            "batch_size": 64, "primary_metric": "acc", "expected_direction": "higher",
            "conditions": [
                {"name": "baseline", "is_baseline": True},
                {"name": "variant"},
            ],
            "rationale": "spec not generated",
        }
    )  # fmt: skip


def _to_result(raw: dict[str, Any]) -> tuple[RunResultOut, list[str]]:
    """Results may hold bare NaN; non-finite values become None plus a check failure."""
    failures = [str(f) for f in raw.get("check_failures") or []]
    matrix = raw.get("acc_matrix") or []
    if not all(_num(v) is not None for row in matrix for v in row):
        failures.append("acc_matrix has non-finite values")
        matrix = []
    scalars: dict[str, float | None] = {}
    for name in ("acc", "bwt", "forgetting", "seconds", "task1_acc_after_task1"):
        scalars[name] = _num(raw.get(name))
        if scalars[name] is None and name in ("acc", "bwt", "forgetting"):
            failures.append(f"{name} is not finite")
    params = raw.get("params")
    out = RunResultOut(
        condition=str(raw.get("condition")),
        seed=int(raw.get("seed", 0)),
        acc_matrix=matrix,
        params=int(params) if isinstance(params, int) else None,
        check_failures=list(dict.fromkeys(failures)),
        **scalars,
    )
    return out, out.check_failures


class ExperimentRunner:
    def __init__(
        self,
        llm: LLM,
        launcher: Launcher,
        store: ExperimentStore,
        plan_store: PlanStore,
        ingestor: Ingestor,
        settings: Settings,
    ) -> None:
        self.llm = llm
        self.launcher = launcher
        self.store = store
        self.plan_store = plan_store
        self.ingestor = ingestor
        self.settings = settings

    def run(
        self,
        plan: ResearchPlan,
        direction: Direction,
        recorder: RunRecorder,
        experiment_id: str | None = None,
        backend: str | None = None,
    ) -> ExperimentRecord:
        if direction.status != "approved":
            raise ValueError(f"direction {direction.id} is {direction.status}, not approved")
        budget = Budget(max_llm_calls=MAX_LLM_CALLS, max_tool_steps=1000)
        temp = self.settings.temperature
        now = _now()
        record = ExperimentRecord(
            experiment_id=experiment_id or new_experiment_id(), plan_id=plan.plan_id, direction_id=direction.id,
            spec=_placeholder_spec(), code_hash="", lock_hash=self._lock_hash(),
            status="writing", run_id=recorder.run_id, created_at=now, updated_at=now,
        )  # fmt: skip
        exp_dir = self.store.create(record)
        st = _State(
            record, exp_dir, recorder, budget,
            Experimenter(self.llm, recorder, budget, temp),
            ResultsCritic(self.llm, recorder, budget, temp), direction,
            backend_hint=backend,
        )  # fmt: skip
        try:
            self._execute(st)
        except _Halt as h:
            self._finish(st, h.status, h.reason)
        except BudgetExceeded:
            self._finish(st, "failed", "budget exhausted")
        except ReplayMiss:
            self._finish(st, "failed", "replay cache miss")
            raise
        except LLMError as e:
            self._finish(st, "failed", f"LLM error: {e}")
        except BaseException as e:
            self._finish(st, "failed", f"internal error: {type(e).__name__}: {e}")
            raise
        return st.record

    # --- stages -------------------------------------------------------------------------

    def _execute(self, st: _State) -> None:
        rec, rcd = st.record, st.recorder
        with rcd.span(
            "handoff", "experimenter", {"task": "spec", "direction": st.direction.id}
        ) as h:
            rec.spec = st.experimenter.spec_for(st.direction, st.backend_hint)
            h.output = rec.spec
        self._save(st)
        with rcd.span("handoff", "experimenter", {"task": "write_regions"}) as h:
            st.regions = st.experimenter.write_regions(rec.spec, load_skeleton(rec.spec.backend))
            h.output = {k: len(v.splitlines()) for k, v in st.regions.items()}

        while True:
            problems, tb = self._build_and_smoke(st)
            if not problems:
                break
            if rec.fix_attempts >= MAX_FIXES:
                raise _Halt("failed", self._brief("; ".join(problems)))
            if self._calls_left(st) - CALLS_PER_STEP < JUDGE_RESERVE:
                raise _Halt(
                    "failed",
                    self._brief(
                        "budget exhausted: a fix would leave too few calls for the hypothesis "
                        f"check; last problems: {'; '.join(problems)}"
                    ),
                )
            rec.fix_attempts += 1
            self._set(st, "fixing")
            with rcd.span("handoff", "experimenter", {"task": "fix", "problems": problems}) as h:
                st.regions = st.experimenter.fix_regions(
                    rec.spec, st.regions, problems, tb, attempt=rec.fix_attempts
                )
                h.output = {k: len(v.splitlines()) for k, v in st.regions.items()}

        self._check_time(st)
        results = self._full_run(st)
        rec.summary = summarise(results, rec.spec)
        self._judge(st)

    def _build_and_smoke(self, st: _State) -> tuple[list[str], str | None]:
        rec, rcd, spec = st.record, st.recorder, st.record.spec
        missing = [k for k in ("model", "train_task") if not st.regions.get(k, "").strip()]
        if missing:
            return [f"region(s) missing or empty: {', '.join(missing)}"], None
        source = ""
        with rcd.span(
            "tool", "sandbox", {"name": "splice", "arguments": {"backend": spec.backend}}
        ) as h:
            try:
                source = splice(load_skeleton(spec.backend), dict(st.regions))  # type: ignore[arg-type]
                h.output = f"{len(source.splitlines())} lines"
            except SpliceError as e:
                h.output = f"error: {e}"
                return [str(e)], None
        with rcd.span("tool", "sandbox", {"name": "static_check", "arguments": {}}) as h:
            problems = static_check(source, spec.backend)
            h.output = problems or "ok"
        if problems:
            return [f"static check: {p}" for p in problems], None

        rec.code_hash = hashlib.sha256(source.encode()).hexdigest()
        (st.exp_dir / "learner.py").write_text(source, encoding="utf-8")
        self._write_spec(st)
        self._set(st, "smoke")
        timeout = SMOKE_S_PER_CONDITION * len(spec.conditions)
        launch, raw, err = self._launch(st, "smoke", timeout)
        if launch.timed_out:
            return [f"smoke run timed out after {timeout:.0f} s"], None
        if raw is None:
            return [err], launch.stderr_tail or None
        problems = []
        for r in raw:
            res, failures = _to_result(r)
            problems += [f"{res.condition}: {f}" for f in failures]
            st.smoke_seconds[res.condition] = res.seconds or 0.0
        return problems, None

    def _check_time(self, st: _State) -> None:
        rec = st.record
        spec = rec.spec
        est = self._estimate(st, spec, spec)
        if est <= MAX_EXPERIMENT_S:
            return
        shrunk = st.experimenter.shrink(spec, est)
        rec.spec = shrunk
        self._save(st)
        est = self._estimate(st, shrunk, spec)
        if est > MAX_EXPERIMENT_S:
            raise _Halt(
                "failed",
                f"exceeds time limit: estimated {est / 60:.0f} min after shrinking, limit 15 min",
            )
        self._write_spec(st)

    @staticmethod
    def _estimate(st: _State, spec: ExperimentSpec, original: ExperimentSpec) -> float:
        smoke = sum(st.smoke_seconds.get(c.name, 0.0) for c in spec.conditions)
        scale = spec.epochs_per_task * spec.n_tasks / original.n_tasks
        return smoke * scale * SEEDS * ESTIMATE_MARGIN

    def _full_run(self, st: _State) -> list[RunResultOut]:
        rec = st.record
        self._set(st, "running")
        launch, raw, err = self._launch(st, "full", MAX_EXPERIMENT_S)
        if launch.timed_out:
            raise _Halt("failed", f"full run timed out after {MAX_EXPERIMENT_S:.0f} s")
        if raw is None:
            raise _Halt("failed", self._brief(f"{err}; {launch.stderr_tail}".strip("; ")))
        results: list[RunResultOut] = []
        failures: list[str] = []
        for r in raw:
            res, fails = _to_result(r)
            results.append(res)
            failures += [f"{res.condition} seed {res.seed}: {f}" for f in fails]
        have = {(r.condition, r.seed) for r in results}
        for c in rec.spec.conditions:
            for seed in range(SEEDS):
                if (c.name, seed) not in have:
                    failures.append(f"{c.name} seed {seed}: no result")
        rec.results = results
        self._save(st)
        if failures:
            raise _Halt("invalid", self._brief("; ".join(dict.fromkeys(failures))))
        return results

    def _judge(self, st: _State) -> None:
        rec = st.record
        self._set(st, "judging")
        skipped: str | None = None
        if self._calls_left(st) < 1:
            skipped = "budget exhausted"
        else:
            try:
                with st.recorder.span(
                    "handoff", "results_critic", {"task": "judge", "direction": st.direction.id}
                ) as h:
                    j = st.critic.judge(st.direction, rec.spec, st.regions, rec.summary)
                    h.output = j
            except BudgetExceeded:
                skipped = "budget exhausted"
            except ReplayMiss:
                raise
            except LLMError as e:
                skipped = self._brief(f"judge error: {e}")
        if skipped is not None:
            # an unchecked result is kept for the user but never becomes citable evidence
            rec.code_matches_hypothesis = None
            rec.verdict_text = UNCHECKED_TEXT.format(skipped)
            rec.verdict = "inconclusive"
            self._finish(st, "done", UNCHECKED_REASON, ingest=False)
            return
        rec.verdict_text = j.verdict_text
        rec.code_matches_hypothesis = j.code_matches_hypothesis
        if not j.code_matches_hypothesis:
            raise _Halt("invalid", "code does not test the hypothesis")
        if not j.spec_matches_hypothesis:
            raise _Halt("invalid", "spec metric or direction does not test the hypothesis")
        rec.verdict = j.verdict
        self._finish(st, "done", None)

    # --- helpers ------------------------------------------------------------------------

    def _launch(
        self, st: _State, mode: Mode, timeout_s: float
    ) -> tuple[LaunchResult, list[dict[str, Any]] | None, str]:
        """Run the sandbox; returns (launch result, raw run dicts or None, error text)."""
        path = st.exp_dir / f"results_{mode}.json"
        path.unlink(missing_ok=True)
        lines: list[dict] = []
        with st.recorder.span(
            "tool", "sandbox", {"name": f"sandbox_{mode}", "arguments": {"timeout_s": timeout_s}}
        ) as h:
            launch = self.launcher.run(st.exp_dir, mode, timeout_s, lines.append)
            raw: list[dict[str, Any]] | None = None
            err = ""
            if not launch.timed_out:
                if launch.returncode != 0:
                    err = f"{mode} run crashed (exit {launch.returncode})"
                elif not path.is_file():
                    err = f"{mode} run wrote no results"
                else:
                    try:
                        data = json.loads(path.read_text(encoding="utf-8"))
                        raw = [r for r in data["runs"] if isinstance(r, dict)]
                    except (ValueError, KeyError, TypeError) as e:
                        err = f"{mode} results unreadable: {e}"
            h.output = {
                "returncode": launch.returncode, "timed_out": launch.timed_out,
                "seconds": round(launch.seconds, 1), "events": len(lines),
                "runs": None if raw is None else len(raw), "error": err or None,
                "stderr_tail": launch.stderr_tail[-500:] or None,
            }  # fmt: skip
        return launch, raw, err

    def _write_spec(self, st: _State) -> None:
        (st.exp_dir / "spec.json").write_text(
            st.record.spec.model_dump_json(indent=2), encoding="utf-8"
        )

    def _lock_hash(self) -> str:
        lock = self.settings.experiments_dir / "requirements.lock"
        if not lock.is_file():
            return ""
        return hashlib.sha256(lock.read_bytes()).hexdigest()

    @staticmethod
    def _calls_left(st: _State) -> int:
        return st.budget.max_llm_calls - st.budget.llm_calls

    @staticmethod
    def _brief(text: str) -> str:
        return text if len(text) <= REASON_CHARS else text[:REASON_CHARS] + "..."

    def _save(self, st: _State) -> None:
        st.record.updated_at = _now()
        self.store.save(st.record)

    def _set(self, st: _State, status: ExperimentStatus) -> None:
        st.record.status = status
        self._save(st)

    def _finish(
        self, st: _State, status: ExperimentStatus, reason: str | None, ingest: bool = True
    ) -> None:
        rec = st.record
        rec.status = status
        rec.reason = reason
        if status != "done":
            rec.verdict = None
        self._save(st)
        outcome: ExperimentOutcome = "failed" if status == "failed" else "invalid"
        if status == "done" and rec.verdict:
            outcome = rec.verdict
        try:
            self.plan_store.set_experiment(
                rec.plan_id, rec.direction_id, rec.experiment_id, outcome
            )
        except KeyError:
            log.warning("plan %s / direction %s vanished", rec.plan_id, rec.direction_id)
        # ingest last, so a later failure cannot leave a failed experiment in the library
        if status == "done" and ingest:
            try:
                self._ingest(st)
            except Exception as e:  # noqa: BLE001  a finished result must survive an ingest failure
                log.warning("ingesting %s failed: %s", rec.experiment_id, e)
                rec.reason = f"not ingested: {type(e).__name__}: {e}"
                self._save(st)
        st.recorder.record("final", "supervisor", st.direction.title, rec.model_dump(mode="json"))

    def _ingest(self, st: _State) -> None:
        rec = st.record
        path = st.exp_dir / "summary.md"
        path.write_text(self._summary_md(st), encoding="utf-8")
        doc_id = rec.experiment_id
        if not doc_id.startswith("exp-"):
            doc_id = f"exp-{doc_id}"
        self.ingestor.ingest_path(
            path, doc_id=doc_id, origin="experiment", title=f"Experiment: {st.direction.title}"
        )
        self.ingestor.retriever.save()

    @staticmethod
    def _summary_md(st: _State) -> str:
        rec, spec, d = st.record, st.record.spec, st.direction
        rows = [
            "| condition | mean ± std | n | diff vs baseline | clear | ACC | learning acc |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in rec.summary:
            diff = "-" if s.diff_vs_baseline is None else f"{s.diff_vs_baseline:+.4f}"
            rows.append(
                f"| {s.name} | {s.mean:.4f} ± {s.std:.4f} | {s.n} | {diff} | {s.clear} | "
                f"{fmt(s.acc_mean)} | {fmt(s.learning_acc_mean)} |"
            )
        conds = "\n".join(
            f"- {c.name}{' (baseline)' if c.is_baseline else ''}: {c.params}"
            for c in spec.conditions
        )
        return (
            f"# Experiment: {d.title}\n\nExperiment id: {rec.experiment_id}\n\n"
            f"## Hypothesis\n\n{d.hypothesis}\n\n"
            f"## Setup\n\nBackend {spec.backend}, benchmark {spec.benchmark} ({spec.n_tasks} tasks), "
            f"{spec.epochs_per_task} epochs per task, batch size {spec.batch_size}. "
            f"Primary metric: {spec.primary_metric} (expected direction: {spec.expected_direction}).\n\n"
            f"{spec.rationale}\n\nConditions:\n{conds}\n\n"
            f"## Results ({spec.primary_metric}, mean ± sample std over seeds)\n\n"
            + "\n".join(rows)
            + f"\n\n## Verdict: {rec.verdict}\n\n{rec.verdict_text or ''}\n\n"
            f"Caveats: {CAVEAT.rstrip('.')}; small models; one benchmark.\n"
        )
