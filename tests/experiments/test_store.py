import re
from pathlib import Path

import pytest

from research_agent.experiments.spec import Condition, ExperimentRecord, ExperimentSpec
from research_agent.experiments.store import ExperimentStore, new_experiment_id


def _record(eid: str, created: str = "2026-01-01T00:00:00") -> ExperimentRecord:
    spec = ExperimentSpec(
        backend="torch",
        benchmark="split_mnist",
        n_tasks=5,
        epochs_per_task=1,
        batch_size=64,
        conditions=[
            Condition(name="base", params={}, is_baseline=True),
            Condition(name="var", params={"lr": 0.1}, is_baseline=False),
        ],
        primary_metric="acc",
        expected_direction="higher",
        rationale="r",
    )
    return ExperimentRecord(
        experiment_id=eid,
        plan_id="plan-a",
        direction_id="d1",
        spec=spec,
        code_hash="c",
        lock_hash="l",
        status="queued",
        run_id="r",
        created_at=created,
        updated_at=created,
    )


def test_experiment_id_format() -> None:
    assert re.fullmatch(r"exp-\d{8}-\d{6}-[0-9a-f]{6}", new_experiment_id())


def test_store_roundtrip_and_id_validation(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "runs")
    rec = _record("exp-a")
    d = store.create(rec)
    assert d == tmp_path / "runs" / "exp-a" and d.is_dir()
    assert store.get("exp-a") == rec
    rec.status = "done"
    store.save(rec)
    got = store.get("exp-a")
    assert got is not None and got.status == "done"
    assert store.get("missing") is None
    assert store.get("../etc") is None
    assert not list(d.glob("*.tmp")) and not list(d.glob(".*.tmp"))
    with pytest.raises(ValueError):
        store.create(_record("../evil"))
    with pytest.raises(ValueError):
        store.save(_record("a/b"))


def test_list_newest_first(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    store.create(_record("old", "2026-01-01T00:00:00"))
    store.create(_record("new", "2026-02-01T00:00:00"))
    assert [r.experiment_id for r in store.list()] == ["new", "old"]
    assert ExperimentStore(tmp_path / "none").list() == []
