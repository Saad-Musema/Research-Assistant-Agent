from __future__ import annotations

import dataclasses
import logging
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from research_agent.types import Usage

logger = logging.getLogger(__name__)

StepKind = Literal["plan", "handoff", "llm", "tool", "critique", "final", "error"]


class Step(BaseModel):
    idx: int
    kind: StepKind
    agent: str
    input: Any = None
    output: Any = None
    started_at: float
    latency_ms: float
    usage: Usage | None = None


class Run(BaseModel):
    run_id: str
    question: str
    created_at: str
    config: dict[str, Any] = Field(default_factory=dict)
    steps: list[Step] = Field(default_factory=list)
    totals: dict[str, float] = Field(default_factory=dict)


class SpanHandle:
    def __init__(self) -> None:
        self.output: Any = None
        self.usage: Usage | None = None


def to_jsonable(x: Any) -> Any:
    """Convert pydantic models, dataclasses and containers to JSON-safe values."""
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json")
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return to_jsonable(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return repr(x)


def _compute_totals(steps: list[Step]) -> dict[str, float]:
    llm = [s for s in steps if s.kind == "llm"]
    return {
        "llm_calls": len(llm),
        # Replayed calls are flagged by the LLM layer as {"cached": true} in the step output.
        "cached_calls": sum(
            1 for s in llm if isinstance(s.output, dict) and s.output.get("cached") is True
        ),
        "tool_calls": sum(1 for s in steps if s.kind == "tool"),
        "input_tokens": sum(s.usage.input_tokens for s in steps if s.usage),
        "output_tokens": sum(s.usage.output_tokens for s in steps if s.usage),
        # Wall clock from first start to last end; spans nest, so summing would double-count.
        "latency_ms": (
            max(s.started_at * 1000 + s.latency_ms for s in steps)
            - min(s.started_at for s in steps) * 1000
            if steps
            else 0.0
        ),
    }


class RunRecorder:
    def __init__(
        self,
        question: str,
        config: dict[str, Any],
        run_id: str | None = None,
        on_step: Callable[[Step], None] | None = None,
    ) -> None:
        now = datetime.now()
        self.run_id = run_id or f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        self.question = question
        self.config = config
        self.created_at = now.isoformat(timespec="seconds")
        self._on_step = on_step
        self._steps: list[Step] = []
        self._lock = threading.Lock()

    def _append(
        self,
        kind: StepKind,
        agent: str,
        input: Any,
        output: Any,
        started_at: float,
        latency_ms: float,
        usage: Usage | None,
    ) -> Step:
        with self._lock:
            step = Step(
                idx=len(self._steps),
                kind=kind,
                agent=agent,
                input=to_jsonable(input),
                output=to_jsonable(output),
                started_at=started_at,
                latency_ms=latency_ms,
                usage=usage,
            )
            self._steps.append(step)
        if self._on_step is not None:
            try:
                self._on_step(step)
            except Exception:
                logger.exception("on_step listener failed")
        return step

    @contextmanager
    def span(self, kind: StepKind, agent: str, input: Any) -> Iterator[SpanHandle]:
        handle = SpanHandle()
        started = time.time()
        t0 = time.perf_counter()
        try:
            yield handle
        except BaseException as exc:
            self._append(
                "error",
                agent,
                input,
                {"error": f"{type(exc).__name__}: {exc}", "span_kind": kind},
                started,
                (time.perf_counter() - t0) * 1000,
                handle.usage,
            )
            raise
        self._append(
            kind,
            agent,
            input,
            handle.output,
            started,
            (time.perf_counter() - t0) * 1000,
            handle.usage,
        )

    def record(
        self, kind: StepKind, agent: str, input: Any, output: Any, usage: Usage | None = None
    ) -> None:
        self._append(kind, agent, input, output, time.time(), 0.0, usage)

    def run(self) -> Run:
        with self._lock:
            steps = list(self._steps)
        return Run(
            run_id=self.run_id,
            question=self.question,
            created_at=self.created_at,
            config=to_jsonable(self.config),
            steps=steps,
            totals=_compute_totals(steps),
        )

    def save(self, runs_dir: Path) -> Path:
        runs_dir.mkdir(parents=True, exist_ok=True)
        path = runs_dir / f"{self.run_id}.json"
        path.write_text(self.run().model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> Run:
        return Run.model_validate_json(Path(path).read_text(encoding="utf-8"))
