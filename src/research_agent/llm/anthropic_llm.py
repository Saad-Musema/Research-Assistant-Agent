import json
from typing import Any

from research_agent.llm.base import (
    INVALID_ARGS_KEY,
    LLMError,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)

_MAX_TOKENS = 4096
_SCHEMA_HINT = "Respond with only a JSON object matching this schema: "


def _to_anthropic(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    system: list[str] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            system.append(m.content)
        elif m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            # consecutive tool results share one user turn
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            blocks += [
                {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                for tc in m.tool_calls
            ]
            if blocks:  # the API rejects empty assistant content
                out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": "user", "content": m.content})
    return "\n\n".join(system), out


class AnthropicLLM:
    def __init__(self, model: str, api_key: str, max_retries: int = 5, client: Any = None) -> None:
        self.model = model
        self.api_key = api_key
        self.max_retries = max_retries
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key, max_retries=self.max_retries)
        return self._client

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        system, msgs = _to_anthropic(messages)
        if json_schema is not None:
            hint = _SCHEMA_HINT + json.dumps(json_schema)
            system = f"{system}\n\n{hint}" if system else hint
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": _MAX_TOKENS,
            "messages": msgs,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        try:
            resp = self._create(kwargs)
        except Exception as e:
            raise LLMError(str(e)) from e
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [
            ToolCall(
                id=b.id,
                name=b.name,
                arguments=b.input
                if isinstance(b.input, dict)
                else {INVALID_ARGS_KEY: str(b.input)},
            )
            for b in resp.content
            if b.type == "tool_use"
        ]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(
                input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens
            ),
            model=getattr(resp, "model", None) or self.model,
        )

    def _create(self, kwargs: dict[str, Any]) -> Any:
        import anthropic

        try:
            return self.client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            # some models reject non-default sampling parameters
            if "temperature" not in str(e).lower():
                raise
            kwargs.pop("temperature", None)
            return self.client.messages.create(**kwargs)
