import pytest
from pydantic import ValidationError

from research_agent.crew.plan_messages import Direction, Novelty, PriorWork


def test_novel_requires_scope() -> None:
    with pytest.raises(ValidationError):
        Novelty.model_validate({"verdict": "novel", "reason": "r", "eids": []})


def test_novelty_rejects_unknown_scope() -> None:
    with pytest.raises(ValidationError):
        Novelty(verdict="novel", reason="r", eids=[], scope="web")  # type: ignore[arg-type]


def test_direction_defaults() -> None:
    d = Direction(
        id="d1",
        title="t",
        summary="s",
        hypothesis="h",
        falsifying_experiment="f",
        smallest_experiment="m",
        baselines=[],
        metrics=[],
        ablations=[],
        confounds=[],
        eids=["E1"],
    )
    assert d.status == "draft" and d.novelty is None and d.prior_work == []
    assert PriorWork(doc_id="x", title="T", eids=["E1"], how_it_differs="h").doc_id == "x"
