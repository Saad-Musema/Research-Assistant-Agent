import re
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from research_agent.trace.recorder import Run, RunRecorder, Step
from research_agent.types import Usage


def test_span_records_latency_and_output() -> None:
    rec = RunRecorder("q", {})
    with rec.span("tool", "scout", {"a": 1}) as h:
        time.sleep(0.01)
        h.output = {"ok": True}
    step = rec.run().steps[0]
    assert step.kind == "tool" and step.agent == "scout"
    assert step.output == {"ok": True}
    assert step.latency_ms >= 5
    assert step.idx == 0


def test_span_exception_recorded_as_error() -> None:
    rec = RunRecorder("q", {})
    with pytest.raises(ValueError), rec.span("llm", "writer", "in"):
        raise ValueError("boom")
    last = rec.run().steps[-1]
    assert last.kind == "error"
    assert "boom" in str(last.output)


def test_totals_aggregate_usage() -> None:
    rec = RunRecorder("q", {})
    with rec.span("llm", "a", "x") as h:
        h.usage = Usage(input_tokens=10, output_tokens=5)
    with rec.span("llm", "a", "y") as h:
        h.usage = Usage(input_tokens=20, output_tokens=5)
    rec.record("tool", "a", "t", "r")
    totals = rec.run().totals
    assert totals["input_tokens"] == 30
    assert totals["output_tokens"] == 10
    assert totals["llm_calls"] == 2
    assert totals["tool_calls"] == 1
    assert totals["cached_calls"] == 0
    assert totals["latency_ms"] >= 0


def test_save_load_roundtrip(tmp_path: Path) -> None:
    rec = RunRecorder("what?", {"model": "m"}, run_id="rid")
    rec.record(
        "plan", "planner", {"q": "what?"}, ["s1"], usage=Usage(input_tokens=1, output_tokens=2)
    )
    path = rec.save(tmp_path / "runs")
    assert path == tmp_path / "runs" / "rid.json"
    loaded = RunRecorder.load(path)
    assert isinstance(loaded, Run)
    assert loaded == rec.run()


def test_on_step_called_per_step_and_errors_swallowed() -> None:
    seen: list[Step] = []
    rec = RunRecorder("q", {}, on_step=seen.append)
    with rec.span("llm", "a", "x"):
        pass
    with rec.span("llm", "a", "y"):
        pass
    assert len(seen) == 2

    def bad(step: Step) -> None:
        raise RuntimeError("listener")

    rec2 = RunRecorder("q", {}, on_step=bad)
    with rec2.span("llm", "a", "x") as h:
        h.output = "fine"
    assert len(rec2.run().steps) == 1


def test_run_id_default_format() -> None:
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", RunRecorder("q", {}).run().run_id)


def test_models_and_dataclasses_made_jsonable(tmp_path: Path) -> None:
    @dataclass
    class D:
        x: int

    rec = RunRecorder("q", {})
    rec.record("tool", "a", Usage(input_tokens=1), D(3))
    step = rec.run().steps[0]
    assert step.input == {"input_tokens": 1, "output_tokens": 0}
    assert step.output == {"x": 3}
    assert RunRecorder.load(rec.save(tmp_path)).steps[0].output == {"x": 3}


def test_totals_latency_is_wall_clock_not_sum_of_nested_spans() -> None:
    import time

    rec = RunRecorder(question="q", config={})
    with rec.span("handoff", "librarian", {}):
        with rec.span("llm", "librarian", {}):
            time.sleep(0.02)
    total = rec.run().totals["latency_ms"]
    outer = max(s.latency_ms for s in rec.run().steps)
    assert total == pytest.approx(outer, abs=2.0)
