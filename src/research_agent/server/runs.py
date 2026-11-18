import asyncio
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

Event = tuple[str, dict[str, Any]]
_POLL_S = 1.0


@dataclass
class _RunState:
    events: list[Event] = field(default_factory=list)
    closed: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)


class RunHub:
    """In-memory per-run event buffers; late subscribers receive all past events first."""

    def __init__(self) -> None:
        self._runs: dict[str, _RunState] = {}
        self._lock = threading.Lock()

    def create(self, run_id: str) -> None:
        with self._lock:
            self._runs[run_id] = _RunState()

    def has(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._runs

    def push(self, run_id: str, name: str, data: dict[str, Any]) -> None:
        state = self._runs[run_id]
        with state.cond:
            state.events.append((name, data))
            if name == "done":
                state.closed = True
            state.cond.notify_all()

    def snapshot(self, run_id: str) -> list[Event]:
        state = self._runs[run_id]
        with state.cond:
            return list(state.events)

    def _wait(self, state: _RunState, start: int) -> tuple[list[Event], bool]:
        with state.cond:
            if len(state.events) <= start and not state.closed:
                state.cond.wait(_POLL_S)
            return state.events[start:], state.closed

    async def subscribe(self, run_id: str) -> AsyncIterator[Event]:
        state = self._runs[run_id]
        i = 0
        while True:
            new, closed = await asyncio.to_thread(self._wait, state, i)
            for ev in new:
                yield ev
            i += len(new)
            if closed and not new:
                return
