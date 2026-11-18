from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from research_agent.types import Usage

__all__ = [
    "INVALID_ARGS_KEY",
    "LLM",
    "LLMError",
    "LLMResponse",
    "Message",
    "ReplayMiss",
    "ToolCall",
    "ToolSpec",
    "ToolsUnsupported",
    "Usage",
]


# Marks tool arguments the model emitted as unparseable JSON; value is the raw text.
INVALID_ARGS_KEY = "__invalid_json__"


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class LLMResponse(BaseModel):
    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str
    cached: bool = False


class LLMError(Exception):
    pass


class ToolsUnsupported(LLMError):
    pass


class ReplayMiss(LLMError):
    def __init__(self, key: str) -> None:
        super().__init__(f"replay cache miss: {key}")
        self.key = key


class LLM(Protocol):
    @property
    def model(self) -> str: ...

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse: ...
