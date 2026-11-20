from typing import Any

import pytest
from pydantic import ValidationError

from research_agent.experiments.spec import Condition, ExperimentSpec, RunResultOut


def _conds(n: int = 2, baselines: int = 1) -> list[Condition]:
    return [
        Condition(name=f"c{i}", params={"lr": 0.1}, is_baseline=i < baselines) for i in range(n)
    ]


def _spec(**kw: Any) -> ExperimentSpec:
    base: dict[str, Any] = {
        "backend": "torch",
        "benchmark": "split_mnist",
        "n_tasks": 5,
        "epochs_per_task": 1,
        "batch_size": 64,
        "conditions": _conds(),
        "primary_metric": "acc",
        "expected_direction": "higher",
        "rationale": "r",
    }
    base.update(kw)
    return ExperimentSpec(**base)


def test_spec_accepts_valid() -> None:
    assert _spec().n_tasks == 5
    assert _spec(benchmark="permuted_mnist", n_tasks=10, conditions=_conds(4)).n_tasks == 10


@pytest.mark.parametrize(
    "kw",
    [
        {"conditions": _conds(5)},
        {"conditions": _conds(1)},
        {"conditions": _conds(3, baselines=2)},
        {"conditions": _conds(3, baselines=0)},
        {"epochs_per_task": 4},
        {"epochs_per_task": 0},
        {"batch_size": 8},
        {"batch_size": 1024},
        {"n_tasks": 7},
        {"benchmark": "permuted_mnist", "n_tasks": 1},
        {"benchmark": "permuted_mnist", "n_tasks": 11},
        {"backend": "tf"},
    ],
)
def test_spec_rejects_over_limits(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _spec(**kw)


def test_nan_acc_matrix_round_trips_through_json() -> None:
    nan = float("nan")
    run = RunResultOut(condition="c", seed=0, acc_matrix=[[nan, None], [0.5, nan]], acc=nan)
    back = RunResultOut.model_validate_json(run.model_dump_json())
    assert back.acc_matrix == [[None, None], [0.5, None]] and back.acc is None


@pytest.mark.parametrize("name", ["", "x" * 65, "a\nb"])
def test_condition_name_is_bounded(name: str) -> None:
    with pytest.raises(ValidationError):
        Condition(name=name)


def test_condition_params_are_bounded() -> None:
    with pytest.raises(ValidationError):
        Condition(name="c", params={"hidden": 10**9})
    with pytest.raises(ValidationError):
        Condition(name="c", params={"s": "x" * 201})
    assert Condition(name="c", params={"hidden": 4096, "lr": 1e-3, "replay": True}).params


def test_rationale_is_bounded() -> None:
    with pytest.raises(ValidationError):
        _spec(rationale="r" * 4001)


def test_direction_verdict_accepts_invalid_and_failed() -> None:
    from research_agent.crew.plan_messages import Direction

    annotation = str(Direction.model_fields["experiment_verdict"].annotation)
    assert "'invalid'" in annotation and "'failed'" in annotation
