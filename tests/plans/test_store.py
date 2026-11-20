import json
import re
import threading
from pathlib import Path

import pytest

from research_agent.crew.plan_messages import Direction, ResearchPlan
from research_agent.plans.store import PlanStore, new_plan_id


def _direction(i: int) -> Direction:
    return Direction(
        id=f"d{i}",
        title=f"t{i}",
        summary="s",
        hypothesis="h",
        falsifying_experiment="f",
        smallest_experiment="m",
        baselines=["b"],
        metrics=["x"],
        ablations=[],
        confounds=[],
        eids=["E1"],
    )


def _plan(plan_id: str, n: int = 2, created: str = "2026-01-01T00:00:00") -> ResearchPlan:
    return ResearchPlan(
        plan_id=plan_id,
        goal="g",
        source_run_ids=[],
        directions=[_direction(i) for i in range(1, n + 1)],
        run_id="r",
        created_at=created,
        updated_at=created,
    )


def test_plan_id_format() -> None:
    assert re.fullmatch(r"plan-\d{8}-\d{6}-[0-9a-f]{6}", new_plan_id())


def test_save_get_roundtrip(tmp_path: Path) -> None:
    store = PlanStore(tmp_path / "plans")
    plan = _plan("plan-a")
    path = store.save(plan)
    assert path.exists()
    assert store.get("plan-a") == plan
    assert store.get("missing") is None
    assert not list(path.parent.glob("*.tmp"))


def test_list_newest_first(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("old", created="2026-01-01T00:00:00"))
    store.save(_plan("new", created="2026-02-01T00:00:00"))
    assert [p.plan_id for p in store.list()] == ["new", "old"]


def test_list_missing_dir_is_empty(tmp_path: Path) -> None:
    assert PlanStore(tmp_path / "nope").list() == []


def test_get_rejects_path_traversal(tmp_path: Path) -> None:
    assert PlanStore(tmp_path / "plans").get("../secret") is None


def test_update_direction_sets_status_note_and_bumps_updated_at(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("p"))
    out = store.update_direction("p", "d2", "approved", "good")
    d = {x.id: x for x in out.directions}
    assert d["d2"].status == "approved" and d["d2"].note == "good"
    assert d["d1"].status == "draft"
    assert out.updated_at > "2026-01-01T00:00:00"
    assert store.get("p") == out


def test_update_unknown_raises_keyerror(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("p"))
    with pytest.raises(KeyError):
        store.update_direction("nope", "d1", "approved", None)
    with pytest.raises(KeyError):
        store.update_direction("p", "d9", "approved", None)


def test_concurrent_updates_do_not_corrupt(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("p", n=8))
    threads = [
        threading.Thread(target=store.update_direction, args=("p", f"d{i}", "approved", f"n{i}"))
        for i in range(1, 9)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = json.loads((tmp_path / "p.json").read_text())
    assert [d["status"] for d in data["directions"]] == ["approved"] * 8
    assert [d["note"] for d in data["directions"]] == [f"n{i}" for i in range(1, 9)]


def test_save_waits_for_in_flight_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("p"))
    read_done, release = threading.Event(), threading.Event()
    real_get = store.get

    def slow_get(plan_id: str) -> ResearchPlan | None:
        plan = real_get(plan_id)
        read_done.set()
        release.wait(2)
        return plan

    monkeypatch.setattr(store, "get", slow_get)
    updater = threading.Thread(target=store.update_direction, args=("p", "d1", "approved", None))
    updater.start()
    assert read_done.wait(2)
    saver = threading.Thread(
        target=store.save, args=(_plan("p").model_copy(update={"goal": "v2"}),)
    )
    saver.start()
    saver.join(0.2)
    release.set()
    updater.join()
    saver.join()
    monkeypatch.undo()
    # The newer save lands after the update instead of being clobbered by its stale write.
    final = store.get("p")
    assert final is not None and final.goal == "v2"


def test_list_skips_corrupt_files(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("good"))
    (tmp_path / "junk.json").write_text("{not json")
    assert [p.plan_id for p in store.list()] == ["good"]


def test_update_direction_keeps_note_unless_given(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    store.save(_plan("p"))
    store.update_direction("p", "d2", "draft", "keep me")
    out = store.update_direction("p", "d2", "approved")
    assert {d.id: d for d in out.directions}["d2"].note == "keep me"
    out = store.update_direction("p", "d2", "approved", None)
    assert {d.id: d for d in out.directions}["d2"].note is None


def test_old_plan_without_experiment_fields_loads(tmp_path: Path) -> None:
    store = PlanStore(tmp_path)
    path = store.save(_plan("plan-old"))
    data = json.loads(path.read_text(encoding="utf-8"))
    for d in data["directions"]:
        d.pop("experiment_id", None)
        d.pop("experiment_verdict", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = store.get("plan-old")
    assert loaded is not None
    assert loaded.directions[0].experiment_id is None
    assert loaded.directions[0].experiment_verdict is None
