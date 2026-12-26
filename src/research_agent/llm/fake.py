import itertools
from collections.abc import Callable
from typing import Any

from research_agent.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage

_ids = itertools.count(1)


def fake_text(s: str) -> LLMResponse:
    return LLMResponse(text=s, tool_calls=[], usage=Usage(), model="fake")


def fake_tool(name: str, **args: Any) -> LLMResponse:
    call = ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args)
    return LLMResponse(text="", tool_calls=[call], usage=Usage(), model="fake")


class FakeLLM:
    model = "fake"

    def __init__(self, script: list[LLMResponse | Callable[[list[Message]], LLMResponse]]) -> None:
        self._script = list(script)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._script:
            raise AssertionError("FakeLLM script exhausted")
        item = self._script.pop(0)
        return item(messages) if callable(item) else item
