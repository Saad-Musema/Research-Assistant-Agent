import json
import math
from typing import Any

import pytest

from research_agent.crew.base import Budget, BudgetExceeded
from research_agent.crew.plan_messages import Direction
from research_agent.experiments.results_critic import (
    ResultsCritic,
    decide_verdict,
    summarise,
)
from research_agent.experiments.spec import ConditionSummary, ExperimentSpec, RunResultOut
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder


def _spec(metric: str = "acc", direction: str = "higher", n_variants: int = 1) -> ExperimentSpec:
    conds: list[dict[str, Any]] = [{"name": "base", "is_baseline": True}]
    conds += [{"name": f"v{i}"} for i in range(n_variants)]
    return ExperimentSpec.model_validate(
        {
            "backend": "torch", "benchmark": "split_mnist", "n_tasks": 5, "epochs_per_task": 1,
            "batch_size": 64, "conditions": conds, "primary_metric": metric,
            "expected_direction": direction, "rationale": "r",
        }
    )


def _results(metric: str, **values: list[float]) -> list[RunResultOut]:
    return [
        RunResultOut(condition=name, seed=i, **{metric: v})
        for name, vs in values.items()
        for i, v in enumerate(vs)
    ]


def _direction() -> Direction:
    return Direction(
        id="d1", title="T", summary="s", hypothesis="h", falsifying_experiment="f",
        smallest_experiment="m", baselines=[], metrics=[], ablations=[], confounds=[], eids=[],
    )


def test_summarise_known_answer() -> None:
    res = _results("acc", base=[0.80, 0.82, 0.81], v0=[0.86, 0.87, 0.85])
    base, var = summarise(res, _spec())
    assert base.name == "base" and base.diff_vs_baseline is None and base.clear is None
    assert base.mean == pytest.approx(0.81) and base.std == pytest.approx(0.01)
    assert var.mean == pytest.approx(0.86) and var.std == pytest.approx(0.01)
    assert var.diff_vs_baseline == pytest.approx(0.05) and var.n == 3
    assert var.clear is True


def test_summarise_not_clear_within_noise() -> None:
    res = _results("acc", base=[0.80, 0.85, 0.75], v0=[0.82, 0.88, 0.78])
    assert summarise(res, _spec())[1].clear is False


def test_summarise_ignores_missing_and_nonfinite_values() -> None:
    res = _results("acc", base=[0.8, 0.82, 0.81], v0=[0.9, math.nan, 0.88])
    res.append(RunResultOut(condition="v0", seed=3, acc=None))
    var = summarise(res, _spec())[1]
    assert var.n == 2 and var.mean == pytest.approx(0.89)


def test_summarise_single_value_is_never_clear() -> None:
    res = _results("acc", base=[0.8, 0.82, 0.81], v0=[0.99])
    assert summarise(res, _spec())[1].clear is False


def _summary(diff: float, clear: bool) -> list[ConditionSummary]:
    return [
        ConditionSummary(name="base", mean=0.5, std=0.01, n=3),
        ConditionSummary(
            name="v0", mean=0.5 + diff, std=0.01, n=3, diff_vs_baseline=diff, clear=clear
        ),
    ]


@pytest.mark.parametrize(
    ("direction", "diff", "clear", "expected"),
    [
        ("higher", 0.05, True, "supported"),
        ("higher", -0.05, True, "refuted"),
        ("higher", 0.05, False, "inconclusive"),
        ("higher", -0.05, False, "inconclusive"),
        ("lower", -0.05, True, "supported"),
        ("lower", 0.05, True, "refuted"),
        ("lower", -0.05, False, "inconclusive"),
    ],
)
def test_decide_verdict_rule(direction: str, diff: float, clear: bool, expected: str) -> None:
    spec = _spec(direction=direction)
    assert decide_verdict(_summary(diff, clear), spec) == expected


def test_decide_verdict_mixed_variants_is_inconclusive() -> None:
    spec = _spec(n_variants=2)
    s = _summary(0.05, True) + [
        ConditionSummary(name="v1", mean=0.4, std=0.01, n=3, diff_vs_baseline=-0.1, clear=True)
    ]
    assert decide_verdict(s, spec) == "inconclusive"
    s[2].clear = False
    assert decide_verdict(s, spec) == "supported"


def _critic(reply: dict[str, Any], max_calls: int = 5) -> tuple[ResultsCritic, FakeLLM, Budget]:
    llm = FakeLLM([fake_text(json.dumps(reply))])
    budget = Budget(max_calls, 5)
    return ResultsCritic(llm, RunRecorder("q", {}), budget, 0.2), llm, budget


_REGIONS = {"model": "def build_net(): ...", "train_task": "def train_epoch(): ..."}


def test_verdict_rule_overrides_model() -> None:
    reply = {"verdict": "supported", "verdict_text": "It worked.", "code_matches_hypothesis": True, "spec_matches_hypothesis": True}
    critic, llm, budget = _critic(reply)
    j = critic.judge(_direction(), _spec(), _REGIONS, _summary(0.05, False))
    assert j.verdict == "inconclusive"
    assert "3 seeds, low statistical power" in j.verdict_text and "It worked." in j.verdict_text
    assert "inconclusive" in llm.calls[0][-1].content and budget.llm_calls == 1


def test_opposite_sign_refuted_only_if_clear() -> None:
    reply = {"verdict": "supported", "verdict_text": "t", "code_matches_hypothesis": True, "spec_matches_hypothesis": True}
    c1, _, _ = _critic(reply)
    not_clear = c1.judge(_direction(), _spec(), _REGIONS, _summary(-0.05, False))
    assert not_clear.verdict == "inconclusive"
    c2, _, _ = _critic(reply)
    assert c2.judge(_direction(), _spec(), _REGIONS, _summary(-0.05, True)).verdict == "refuted"


def test_expected_direction_lower_for_forgetting() -> None:
    spec = _spec(metric="forgetting", direction="lower")
    reply = {"verdict": "refuted", "verdict_text": "t", "code_matches_hypothesis": True, "spec_matches_hypothesis": True}
    critic, _, _ = _critic(reply)
    assert critic.judge(_direction(), spec, _REGIONS, _summary(-0.2, True)).verdict == "supported"


def test_code_mismatch_marks_invalid_flag() -> None:
    reply = {"verdict": "supported", "verdict_text": "t", "code_matches_hypothesis": False, "spec_matches_hypothesis": True}
    critic, _, _ = _critic(reply)
    j = critic.judge(_direction(), _spec(), _REGIONS, _summary(0.05, True))
    assert j.code_matches_hypothesis is False


def test_budget_counts_every_call() -> None:
    ok = {"verdict": "supported", "verdict_text": "t", "code_matches_hypothesis": True, "spec_matches_hypothesis": True}
    llm = FakeLLM([fake_text("garbage"), fake_text(json.dumps(ok))])
    budget = Budget(2, 5)
    critic = ResultsCritic(llm, RunRecorder("q", {}), budget, 0.2)
    critic.judge(_direction(), _spec(), _REGIONS, _summary(0.05, True))
    assert budget.llm_calls == 2
    with pytest.raises(BudgetExceeded):
        critic.judge(_direction(), _spec(), _REGIONS, _summary(0.05, True))


def _cl_run(name: str, seed: int, diag: list[float], last: list[float]) -> RunResultOut:
    n = len(diag)
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            m[i][j] = last[j] if i == n - 1 else diag[j]
    forgetting = sum(max(m[k][j] for k in range(j, n - 1)) - last[j] for j in range(n - 1))
    bwt = sum(last[j] - diag[j] for j in range(n - 1)) / (n - 1)
    return RunResultOut(condition=name, seed=seed, acc_matrix=m, acc=sum(last) / n,
                        bwt=bwt, forgetting=forgetting / (n - 1))  # fmt: skip


def test_frozen_variant_cannot_support_a_forgetting_hypothesis() -> None:
    res = []
    for s, e in enumerate((0.0, 0.01, -0.01)):
        res.append(_cl_run("base", s, [1.0] * 5, [0.5 + e] * 4 + [1.0]))
        # learns task 1, then stops: no forgetting, same ACC, no plasticity
        res.append(_cl_run("v0", s, [1.0] + [0.5 + e] * 4, [1.0] + [0.5 + e] * 4))
    for metric, direction in (("forgetting", "lower"), ("bwt", "higher")):
        spec = _spec(metric=metric, direction=direction)
        summary = summarise(res, spec)
        var = summary[1]
        assert var.clear is False and var.note and "plasticity" in var.note
        assert var.acc_mean == pytest.approx(summary[0].acc_mean)
        assert decide_verdict(summary, spec) == "inconclusive"


def test_plastic_variant_can_support_a_forgetting_hypothesis() -> None:
    res = []
    for s, e in enumerate((0.0, 0.01, -0.01)):
        res.append(_cl_run("base", s, [1.0] * 5, [0.5 + e] * 4 + [1.0]))
        res.append(_cl_run("v0", s, [0.99] * 5, [0.9 + e] * 4 + [0.99]))
    spec = _spec(metric="forgetting", direction="lower")
    summary = summarise(res, spec)
    assert summary[1].clear is True and summary[1].note is None
    assert decide_verdict(summary, spec) == "supported"


def test_deterministic_tiny_difference_is_not_clear() -> None:
    res = _results("acc", base=[0.8, 0.8, 0.8], v0=[0.801, 0.801, 0.801])
    assert summarise(res, _spec())[1].clear is False


def test_verdict_text_names_the_plasticity_trade() -> None:
    res = []
    for s, e in enumerate((0.0, 0.01, -0.01)):
        res.append(_cl_run("base", s, [1.0] * 5, [0.5 + e] * 4 + [1.0]))
        res.append(_cl_run("v0", s, [1.0] + [0.5 + e] * 4, [1.0] + [0.5 + e] * 4))
    spec = _spec(metric="forgetting", direction="lower")
    reply = {"verdict": "supported", "verdict_text": "t", "code_matches_hypothesis": True,
             "spec_matches_hypothesis": True}  # fmt: skip
    critic, llm, _ = _critic(reply)
    j = critic.judge(_direction(), spec, _REGIONS, summarise(res, spec))
    assert j.verdict == "inconclusive" and "traded plasticity for retention" in j.verdict_text
    assert "learning acc" in llm.calls[0][-1].content
