import json
from pathlib import Path
from typing import Any

import pytest

from research_agent.crew.base import Budget, BudgetExceeded
from research_agent.crew.plan_messages import Direction
from research_agent.experiments import prompts
from research_agent.experiments.experimenter import (
    Experimenter,
    load_skeleton,
    prepare_learner,
)
from research_agent.experiments.spec import Condition, ExperimentSpec
from research_agent.experiments.splice import region_bodies
from research_agent.experiments.static_check import static_check
from research_agent.llm.base import LLMError
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder


def _direction() -> Direction:
    return Direction(
        id="d1",
        title="EWC on PC",
        summary="s",
        hypothesis="h",
        falsifying_experiment="f",
        smallest_experiment="m",
        baselines=[],
        metrics=[],
        ablations=[],
        confounds=[],
        eids=[],
    )


def _spec_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "backend": "torch",
        "benchmark": "split_mnist",
        "n_tasks": 5,
        "epochs_per_task": 2,
        "batch_size": 64,
        "conditions": [
            {"name": "plain", "params": {}, "is_baseline": True},
            {"name": "ewc", "params": {"lam": 100.0}, "is_baseline": False},
        ],
        "primary_metric": "forgetting",
        "expected_direction": "lower",
        "rationale": "r",
    }
    base.update(kw)
    return base


def _spec(**kw: Any) -> ExperimentSpec:
    return ExperimentSpec.model_validate(_spec_dict(**kw))


def _exp(script: list[Any], max_calls: int = 10) -> tuple[Experimenter, FakeLLM, Budget]:
    llm = FakeLLM(script)
    budget = Budget(max_calls, 10)
    return Experimenter(llm, RunRecorder("q", {}), budget, 0.2), llm, budget


def test_spec_repair_then_valid() -> None:
    bad = fake_text(json.dumps(_spec_dict(n_tasks=4)))
    good = fake_text(json.dumps(_spec_dict()))
    exp, llm, budget = _exp([bad, good])
    spec = exp.spec_for(_direction(), None)
    assert spec.n_tasks == 5 and len(llm.calls) == 2 and budget.llm_calls == 2
    assert "n_tasks == 5" in llm.calls[1][-1].content


def test_spec_over_limits_rejected_after_repair() -> None:
    bad = fake_text(json.dumps(_spec_dict(epochs_per_task=9)))
    exp, _, _ = _exp([bad, bad])
    with pytest.raises(LLMError):
        exp.spec_for(_direction(), None)


def test_backend_hint_is_binding_and_in_prompt() -> None:
    exp, llm, _ = _exp([fake_text(json.dumps(_spec_dict(backend="torch")))])
    spec = exp.spec_for(_direction(), "fabricpc")
    assert spec.backend == "fabricpc"
    assert "fabricpc" in llm.calls[0][-1].content


def test_write_regions_and_fix_regions_use_cheatsheet() -> None:
    regions = {"model": "x = 1", "train_task": "y = 2"}
    exp, llm, _ = _exp([fake_text(json.dumps(regions)), fake_text(json.dumps(regions))])
    spec = _spec()
    skeleton = load_skeleton("torch")
    assert exp.write_regions(spec, skeleton) == regions
    out = exp.fix_regions(spec, regions, ["line 3: use of 'getattr' is not allowed"], "Trace...")
    assert out == regions
    system = llm.calls[0][0].content
    assert "def train_epoch" in system and "learner.state" in system
    fix_user = llm.calls[1][-1].content
    assert "getattr" in fix_user and "Trace..." in fix_user and "x = 1" in fix_user


def test_write_regions_rejects_missing_keys() -> None:
    exp, _, _ = _exp([fake_text('{"model": "x"}'), fake_text('{"model": "x"}')])
    with pytest.raises(LLMError):
        exp.write_regions(_spec(), load_skeleton("torch"))


def test_prepare_learner_default_regions_pass_both_backends() -> None:
    for backend, model, train in (
        ("torch", prompts.TORCH_REGION_MODEL, prompts.TORCH_REGION_TRAIN),
        ("fabricpc", prompts.FABRIC_REGION_MODEL, prompts.FABRIC_REGION_TRAIN),
    ):
        spec = _spec(backend=backend)
        source, problems = prepare_learner(spec, {"model": model, "train_task": train})
        assert problems == [] and "def build(" in source


def test_prepare_learner_reports_static_problems_and_splice_errors() -> None:
    spec = _spec()
    _, problems = prepare_learner(
        spec, {"model": prompts.TORCH_REGION_MODEL, "train_task": "z = getattr(a, 'b')"}
    )
    assert any("getattr" in p for p in problems)
    _, problems = prepare_learner(spec, {"model": "# --- AGENT: model ---", "train_task": "pass"})
    assert problems and "marker" in problems[0]


def test_cheatsheet_examples_match_skeletons_and_pass_static_check() -> None:
    for backend, model, train in (
        ("torch", prompts.TORCH_REGION_MODEL, prompts.TORCH_REGION_TRAIN),
        ("fabricpc", prompts.FABRIC_REGION_MODEL, prompts.FABRIC_REGION_TRAIN),
    ):
        bodies = region_bodies(load_skeleton(backend))
        assert bodies["model"].strip() == model.strip()
        assert bodies["train_task"].strip() == train.strip()
    assert static_check(prompts.TORCH_REPLAY_TRAIN, "torch") == []
    sheet = prompts.CHEATSHEETS["fabricpc"]
    assert "getattr" in sheet and "learner.state" in sheet and "1,000,000" in sheet
    assert "underscore" in sheet and "tb_frame" in sheet


def test_skeletons_keep_os_and_sys_out_of_region_scope() -> None:
    import ast

    for backend in ("torch", "fabricpc"):
        tree = ast.parse(load_skeleton(backend))
        imported = {
            a.asname or a.name.split(".")[0]
            for n in tree.body
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in n.names
        }
        roots = {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
        assert not {"os", "sys", "importlib", "builtins"} & (imported | roots), backend


def test_shrink_reduces_work_deterministically() -> None:
    exp, llm, _ = _exp([])
    spec = _spec(
        epochs_per_task=3,
        conditions=[
            {"name": "b", "is_baseline": True},
            {"name": "v1"},
            {"name": "v2"},
            {"name": "v3"},
        ],
    )
    small = exp.shrink(spec, 4000.0)
    assert small.epochs_per_task == 1 and len(small.conditions) < 4
    assert sum(c.is_baseline for c in small.conditions) == 1
    assert exp.shrink(spec, 10.0) == spec
    assert llm.calls == []
    perm = _spec(
        benchmark="permuted_mnist",
        n_tasks=10,
        epochs_per_task=1,
        conditions=[Condition(name="b", is_baseline=True), Condition(name="v")],
    )
    assert 2 <= exp.shrink(perm, 4000.0).n_tasks < 10


def test_budget_counts_every_call_and_stops() -> None:
    regions = json.dumps({"model": "x = 1", "train_task": "y = 2"})
    exp, llm, budget = _exp([fake_text("nope"), fake_text(regions), fake_text(regions)], 2)
    assert exp.write_regions(_spec(), load_skeleton("torch"))["model"] == "x = 1"
    assert budget.llm_calls == 2
    with pytest.raises(BudgetExceeded):
        exp.fix_regions(_spec(), {"model": "", "train_task": ""}, ["p"], None)
    assert len(llm.calls) == 2


def test_skeleton_found_from_project_cwd_when_installed_elsewhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from research_agent.experiments import experimenter

    repo = Path(experimenter.__file__).resolve().parents[3]
    fake_module = tmp_path / "site-packages" / "research_agent" / "experiments" / "experimenter.py"
    monkeypatch.setattr(experimenter, "__file__", str(fake_module))
    monkeypatch.chdir(repo)
    assert experimenter.harness_src_dir() == (repo / "experiments_harness" / "src").resolve()
    assert "AGENT: model" in experimenter.load_skeleton("torch")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        experimenter.harness_src_dir()


def test_fix_prompts_differ_per_attempt_so_cache_cannot_repeat_a_failed_fix() -> None:
    seen: list[str] = []

    def reply(messages: list[Any]) -> Any:
        seen.append(messages[-1].content)
        return fake_text(json.dumps({"model": "x = 1", "train_task": "y = 2"}))

    exp = Experimenter(FakeLLM([reply, reply]), RunRecorder("q", {}), Budget(10, 10), 0.2)
    exp.fix_regions(_spec(), {"model": "a", "train_task": "b"}, ["p"], None, attempt=1)
    exp.fix_regions(_spec(), {"model": "a", "train_task": "b"}, ["p"], None, attempt=2)
    assert seen[0] != seen[1]
    assert "Fix attempt 2" in seen[1] and "do not repeat" in seen[1]
