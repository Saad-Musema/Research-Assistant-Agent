import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from research_agent.app import Services, run_experiment
from research_agent.config import Settings
from research_agent.crew.plan_messages import Direction, ResearchPlan
from research_agent.experiments import prompts
from research_agent.experiments.experimenter import load_skeleton
from research_agent.experiments.runner import ExperimentRunner
from research_agent.experiments.sandbox import (
    FakeLauncher,
    LaunchResult,
    Mode,
    SandboxExecLauncher,
)
from research_agent.experiments.store import ExperimentStore
from research_agent.ingest.ingestor import Ingestor
from research_agent.ingest.store import ChunkStore
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.plans.store import PlanStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.retrieval.retriever import HybridRetriever
from research_agent.trace.recorder import RunRecorder

GOOD = {"model": prompts.TORCH_REGION_MODEL, "train_task": prompts.TORCH_REGION_TRAIN}
BAD = {"model": "import os\n" + prompts.TORCH_REGION_MODEL, "train_task": GOOD["train_task"]}


def _spec_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "backend": "torch",
        "benchmark": "split_mnist",
        "n_tasks": 5,
        "epochs_per_task": 2,
        "batch_size": 64,
        "conditions": [
            {"name": "plain", "params": {}, "is_baseline": True},
            {"name": "wide", "params": {"hidden": 512}, "is_baseline": False},
        ],
        "primary_metric": "acc",
        "expected_direction": "higher",
        "rationale": "wider nets forget less",
    }
    base.update(kw)
    return base


def _judge(verdict: str = "supported", matches: bool = True) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "verdict_text": "Wide beats plain.",
        "code_matches_hypothesis": matches,
        "spec_matches_hypothesis": True,
    }


def _run_entry(cond: str, seed: int, acc: float, secs: float = 1.0, **kw: Any) -> dict[str, Any]:
    run = {
        "condition": cond, "seed": seed, "acc_matrix": [[acc] * 5 for _ in range(5)], "acc": acc,
        "bwt": -0.1, "forgetting": 0.1, "params": 1000, "seconds": secs,
        "task1_acc_after_task1": 0.97, "check_failures": [],
    }  # fmt: skip
    run.update(kw)
    return run


def _smoke(secs: float = 1.0) -> dict[str, Any]:
    return {
        "mode": "smoke",
        "runs": [_run_entry("plain", 0, 0.9, secs), _run_entry("wide", 0, 0.9, secs)],
    }


def _full(**kw: Any) -> dict[str, Any]:
    runs = []
    for seed, jitter in enumerate((0.0, 0.01, -0.01)):
        runs.append(_run_entry("plain", seed, 0.70 + jitter))
        runs.append(_run_entry("wide", seed, 0.85 + jitter, **kw))
    return {"mode": "full", "runs": runs}


def _llm(*items: Any) -> FakeLLM:
    return FakeLLM([fake_text(x if isinstance(x, str) else json.dumps(x)) for x in items])


def _direction(status: str = "approved") -> Direction:
    return Direction(
        id="d1", title="Wider nets", summary="s", hypothesis="h", falsifying_experiment="f",
        smallest_experiment="m", baselines=["b"], metrics=["acc"], ablations=[], confounds=[],
        eids=[], status=status,  # type: ignore[arg-type]
    )  # fmt: skip


def _plan(direction: Direction) -> ResearchPlan:
    return ResearchPlan(
        plan_id="plan-1", goal="g", source_run_ids=[], directions=[direction], run_id="r",
        created_at="2026-01-01T00:00:00", updated_at="2026-01-01T00:00:00",
    )  # fmt: skip


class Env:
    def __init__(self, tmp_path: Path, llm: FakeLLM, launcher: Any, status: str = "approved"):
        self.settings = Settings(
            data_dir=tmp_path / "data", runs_dir=tmp_path / "runs",
            experiments_dir=tmp_path / "experiments", provider="fake",
        )  # fmt: skip
        assert self.settings.plans_dir is not None
        self.db = ChunkStore(tmp_path / "lib.db")
        self.retriever = HybridRetriever(self.db, HashEmbedder(), tmp_path / "idx")
        self.ingestor = Ingestor(self.db, self.retriever, 1200, 150)
        self.store = ExperimentStore(self.settings.experiments_dir / "runs")
        self.plan_store = PlanStore(self.settings.plans_dir)
        self.direction = _direction(status)
        self.plan = _plan(self.direction)
        self.plan_store.save(self.plan)
        self.llm = llm
        self.launcher = launcher
        self.recorder = RunRecorder("g", {})
        self.runner = ExperimentRunner(
            llm, launcher, self.store, self.plan_store, self.ingestor, self.settings
        )

    def run(self) -> Any:
        return self.runner.run(self.plan, self.direction, self.recorder)

    def plan_direction(self) -> Direction:
        plan = self.plan_store.get("plan-1")
        assert plan is not None
        return plan.directions[0]


class ModeLauncher:
    """Per-mode canned behaviour: a result dict, or 'timeout' / 'crash'."""

    def __init__(self, modes: dict[str, Any]) -> None:
        self.modes = modes
        self.calls: list[tuple[str, float]] = []

    def run(
        self, exp_dir: Path, mode: Mode, timeout_s: float, on_line: Callable[[dict], None]
    ) -> LaunchResult:
        self.calls.append((mode, timeout_s))
        item = self.modes[mode]
        if callable(item):
            item = item(len([c for c in self.calls if c[0] == mode]))
        if item == "timeout":
            return LaunchResult(-9, True, "", timeout_s)
        if item == "crash":
            return LaunchResult(1, False, "Traceback: boom", 1.0)
        (exp_dir / f"results_{mode}.json").write_text(json.dumps(item))
        return LaunchResult(0, False, "", 1.0)


def _happy(tmp_path: Path, **kw: Any) -> Env:
    llm = _llm(_spec_dict(), GOOD, _judge())
    return Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}), **kw)


def test_happy_path_done_ingested_and_plan_updated(tmp_path: Path) -> None:
    env = _happy(tmp_path)
    rec = env.run()
    assert rec.status == "done" and rec.verdict == "supported"
    assert rec.fix_attempts == 0 and len(rec.results) == 6
    assert (
        rec.code_hash and rec.verdict_text and "3 seeds, low statistical power" in rec.verdict_text
    )
    assert env.store.get(rec.experiment_id) == rec
    doc = env.db.get_doc(rec.experiment_id)
    assert doc is not None and doc.origin == "experiment"
    assert doc.title == "Experiment: Wider nets"
    summary = (env.store.root / rec.experiment_id / "summary.md").read_text()
    assert "0.8500" in summary and "±" in summary and "3 seeds, low statistical power" in summary
    d = env.plan_direction()
    assert d.experiment_id == rec.experiment_id and d.experiment_verdict == "supported"
    # learner.py is the spliced skeleton, spec.json is what the harness reads
    exp_dir = env.store.root / rec.experiment_id
    assert "def build_net" in (exp_dir / "learner.py").read_text()
    assert json.loads((exp_dir / "spec.json").read_text())["epochs_per_task"] == 2
    steps = [(s.kind, s.agent) for s in env.recorder.run().steps]
    for want in (
        ("llm", "experimenter"), ("llm", "results_critic"), ("tool", "sandbox"),
        ("handoff", "experimenter"), ("handoff", "results_critic"),
    ):  # fmt: skip
        assert want in steps
    names = [s.input["name"] for s in env.recorder.run().steps if s.kind == "tool"]
    assert names == ["splice", "static_check", "sandbox_smoke", "sandbox_full"]
    smoke, full = env.launcher.calls[0], env.launcher.calls[1]
    assert smoke[1] == "smoke" and smoke[2] == 120.0 and full[1] == "full" and full[2] == 900.0


def test_static_failure_then_fix_succeeds(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), BAD, GOOD, _judge())
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "done" and rec.fix_attempts == 1
    fix_prompt = llm.calls[2][-1].content
    assert "import of 'os'" in fix_prompt


def test_smoke_failure_feeds_traceback_to_fix(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), GOOD, GOOD, _judge())
    launcher = ModeLauncher({"smoke": lambda n: "crash" if n == 1 else _smoke(), "full": _full()})
    env = Env(tmp_path, llm, launcher)
    rec = env.run()
    assert rec.status == "done" and rec.fix_attempts == 1
    assert "Traceback: boom" in llm.calls[2][-1].content


def test_smoke_check_failure_goes_to_fix_loop(tmp_path: Path) -> None:
    bad_smoke = _smoke()
    bad_smoke["runs"][0]["check_failures"] = ["baseline task-1 accuracy 0.4 below floor 0.85"]
    llm = _llm(_spec_dict(), GOOD, GOOD, _judge())
    launcher = ModeLauncher({"smoke": lambda n: bad_smoke if n == 1 else _smoke(), "full": _full()})
    rec = Env(tmp_path, llm, launcher).run()
    assert rec.status == "done" and rec.fix_attempts == 1
    assert "below floor" in llm.calls[2][-1].content


def test_two_failed_fixes_mark_failed_not_ingested(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), BAD, BAD, BAD)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "failed" and rec.fix_attempts == 2
    assert rec.reason and "static check" in rec.reason
    assert env.db.get_doc(rec.experiment_id) is None
    assert env.launcher.calls == []
    assert env.plan_direction().experiment_verdict == "failed"
    assert env.plan_direction().experiment_id == rec.experiment_id


def test_full_run_check_failure_marks_invalid_not_ingested(tmp_path: Path) -> None:
    full = _full(check_failures=["acc_matrix[0][0]=1.5 outside [0.0, 1.0]"])
    llm = _llm(_spec_dict(), GOOD)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": full}))
    rec = env.run()
    assert rec.status == "invalid" and rec.verdict is None
    assert rec.reason and "outside" in rec.reason
    assert len(llm.calls) == 2  # no judge call on invalid numbers
    assert env.db.get_doc(rec.experiment_id) is None
    assert env.plan_direction().experiment_verdict == "invalid"


def test_bare_nan_in_results_is_a_check_failure(tmp_path: Path) -> None:
    class NanLauncher(FakeLauncher):
        def run(self, exp_dir: Path, mode: Mode, timeout_s: float, on_line: Callable[[dict], None]):  # type: ignore[no-untyped-def]
            res = super().run(exp_dir, mode, timeout_s, on_line)
            if mode == "full":
                p = exp_dir / "results_full.json"
                p.write_text(p.read_text().replace('"acc": 0.85,', '"acc": NaN,', 1))
            return res

    llm = _llm(_spec_dict(), GOOD)
    env = Env(tmp_path, llm, NanLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "invalid" and rec.reason and "not finite" in rec.reason
    assert env.store.get(rec.experiment_id) is not None  # record reloads despite NaN


def test_code_not_testing_hypothesis_marks_invalid(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), GOOD, _judge(matches=False))
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "invalid" and rec.code_matches_hypothesis is False
    assert rec.reason and "does not test the hypothesis" in rec.reason
    assert env.db.get_doc(rec.experiment_id) is None


def test_timeout_marks_failed(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), GOOD)
    launcher = ModeLauncher({"smoke": _smoke(), "full": "timeout"})
    env = Env(tmp_path, llm, launcher)
    rec = env.run()
    assert rec.status == "failed" and rec.reason and "timed out" in rec.reason
    assert env.db.get_doc(rec.experiment_id) is None
    assert env.plan_direction().experiment_verdict == "failed"


def test_estimate_over_limit_shrinks_once_then_fails(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), GOOD)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(1000.0), "full": _full()}))
    rec = env.run()
    assert rec.status == "failed" and rec.reason and "exceeds time limit" in rec.reason
    assert rec.spec.epochs_per_task == 1  # shrunk once
    assert [c[1] for c in env.launcher.calls] == ["smoke"]


def test_estimate_over_limit_shrinks_and_runs(tmp_path: Path) -> None:
    # 2 conditions x 100 s x 3 epochs x 3 seeds x 1.2 = 2160 s; one epoch -> 720 s
    llm = _llm(_spec_dict(epochs_per_task=3), GOOD, _judge())
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(100.0), "full": _full()}))
    rec = env.run()
    assert rec.status == "done" and rec.spec.epochs_per_task == 1
    spec_json = json.loads((env.store.root / rec.experiment_id / "spec.json").read_text())
    assert spec_json["epochs_per_task"] == 1


def test_rejects_unapproved_direction(tmp_path: Path) -> None:
    llm = _llm()
    env = Env(tmp_path, llm, FakeLauncher({}), status="draft")
    with pytest.raises(ValueError, match="approved"):
        env.run()
    assert llm.calls == [] and env.store.list() == []


def test_llm_calls_never_exceed_8(tmp_path: Path) -> None:
    llm = _llm(_spec_dict(), BAD, BAD, BAD, GOOD)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert len(llm.calls) <= 8
    assert rec.status == "failed" and rec.fix_attempts == 2


def test_fix_attempt_not_started_when_it_would_starve_the_judge(tmp_path: Path) -> None:
    junk = "not json"
    # spec, code and fix 1 each need a repair: 6 calls; fix 2 could use the judge's last 2
    llm = _llm(junk, _spec_dict(), junk, BAD, junk, BAD, junk, GOOD, _judge())
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert len(llm.calls) == 6 and rec.fix_attempts == 1
    assert rec.status == "failed" and rec.reason and rec.reason.startswith("budget exhausted")
    assert env.db.get_doc(rec.experiment_id) is None


def test_judge_error_gives_unchecked_inconclusive_not_ingested(tmp_path: Path) -> None:
    junk = "not json"
    llm = _llm(_spec_dict(), GOOD, junk, junk)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "done" and rec.verdict == "inconclusive"
    assert rec.code_matches_hypothesis is None
    assert rec.verdict_text and rec.verdict_text.startswith("not checked against the hypothesis: ")
    assert rec.reason == "not ingested: hypothesis check not run"
    assert env.db.get_doc(rec.experiment_id) is None
    assert env.plan_direction().experiment_verdict == "inconclusive"


def test_judge_reply_without_checks_is_not_a_pass(tmp_path: Path) -> None:
    partial = {"verdict": "supported", "verdict_text": "t"}
    llm = _llm(_spec_dict(), GOOD, partial, partial)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.verdict == "inconclusive" and env.db.get_doc(rec.experiment_id) is None


def test_spec_not_testing_hypothesis_marks_invalid(tmp_path: Path) -> None:
    judge = {**_judge(), "spec_matches_hypothesis": False}
    llm = _llm(_spec_dict(), GOOD, judge)
    env = Env(tmp_path, llm, FakeLauncher({"smoke": _smoke(), "full": _full()}))
    rec = env.run()
    assert rec.status == "invalid" and rec.reason and "spec" in rec.reason
    assert env.db.get_doc(rec.experiment_id) is None


@pytest.mark.parametrize("outcome", ["done", "failed", "invalid"])
def test_final_step_carries_the_record(tmp_path: Path, outcome: str) -> None:
    judge = _judge(matches=outcome != "invalid")
    launcher: Any = FakeLauncher({"smoke": _smoke(), "full": _full()})
    if outcome == "failed":
        launcher = ModeLauncher({"smoke": _smoke(), "full": "timeout"})
    env = Env(tmp_path, _llm(_spec_dict(), GOOD, judge), launcher)
    rec = env.run()
    assert rec.status == outcome
    last = env.recorder.run().steps[-1]
    assert (last.kind, last.agent, last.input) == ("final", "supervisor", "Wider nets")
    assert last.output["experiment_id"] == rec.experiment_id
    assert last.output["status"] == outcome


def test_set_experiment_updates_only_that_direction(tmp_path: Path) -> None:
    env = _happy(tmp_path)
    plan = env.plan_store.set_experiment("plan-1", "d1", "exp-x", "invalid")
    assert plan.directions[0].experiment_id == "exp-x"
    assert plan.directions[0].experiment_verdict == "invalid"
    with pytest.raises(KeyError):
        env.plan_store.set_experiment("plan-1", "nope", "exp-x", "failed")


# --- app.run_experiment -------------------------------------------------------------------


def _services(env: Env) -> Services:
    return Services(
        store=env.db, retriever=env.retriever, ingestor=env.ingestor,
        arxiv=None, registry=None, settings=env.settings,
    )  # type: ignore[arg-type]  # fmt: skip


def test_app_run_experiment_returns_record_and_saves_trace(tmp_path: Path) -> None:
    env = _happy(tmp_path)
    steps: list[Any] = []
    rec, path = run_experiment(
        env.settings, "plan-1", "d1", llm=env.llm, services=_services(env),
        launcher=env.launcher, on_step=steps.append, run_id="run-xyz",
    )  # fmt: skip
    assert rec.status == "done" and rec.run_id == "run-xyz"
    assert path == env.settings.runs_dir / "run-xyz.json" and path.is_file()
    saved = json.loads(path.read_text())
    assert saved["config"]["kind"] == "experiment" and steps


def test_app_run_experiment_rejects_unapproved(tmp_path: Path) -> None:
    env = Env(tmp_path, _llm(), FakeLauncher({}), status="draft")
    with pytest.raises(ValueError, match="approved"):
        run_experiment(
            env.settings,
            "plan-1",
            "d1",
            llm=env.llm,
            services=_services(env),
            launcher=env.launcher,
        )


def test_app_run_experiment_requires_environment(tmp_path: Path) -> None:
    env = _happy(tmp_path)
    with pytest.raises(RuntimeError, match="experiment environment not set up"):
        run_experiment(env.settings, "plan-1", "d1", llm=env.llm, services=_services(env))


# --- real sandbox end to end ----------------------------------------------------------------

MAIN_CHECKOUT = Path("/Users/mac/Desktop/Research-Assistant-Agent")
EXP_PY = MAIN_CHECKOUT / "experiments" / ".venv" / "bin" / "python"
MNIST = MAIN_CHECKOUT / "data" / "mnist.npz"
HARNESS = Path(__file__).resolve().parents[2] / "experiments_harness" / "src"


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS-only")
@pytest.mark.skipif(not (EXP_PY.exists() and MNIST.exists()), reason="experiment env missing")
def test_end_to_end_real_sandbox_torch_split_mnist(tmp_path: Path) -> None:
    spec = _spec_dict(
        epochs_per_task=1,
        conditions=[
            {"name": "plain", "params": {"hidden": 64}, "is_baseline": True},
            {"name": "wide", "params": {"hidden": 128}, "is_baseline": False},
        ],
    )
    assert load_skeleton("torch")  # default regions come from the skeleton / cheat-sheet
    llm = _llm(spec, GOOD, _judge("inconclusive"))
    launcher = SandboxExecLauncher(EXP_PY, HARNESS, mnist=MNIST)
    env = Env(tmp_path, llm, launcher)
    t0 = time.monotonic()
    rec = env.run()
    wall = time.monotonic() - t0
    print(f"e2e wall time: {wall:.1f}s verdict={rec.verdict} status={rec.status}")
    assert rec.status == "done", rec.reason
    assert rec.verdict in ("supported", "refuted", "inconclusive")
    assert len(rec.results) == 6 and wall < 300
    assert rec.reason is None and env.db.get_doc(rec.experiment_id) is not None
    assert env.recorder.run().steps[-1].kind == "final"
