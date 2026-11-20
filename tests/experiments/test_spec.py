from typing import Any

import pytest
from pydantic import ValidationError

from research_agent.experiments.spec import Condition, ExperimentSpec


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
