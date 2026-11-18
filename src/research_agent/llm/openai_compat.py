import json
import time
from collections.abc import Callable
from typing import Any

from research_agent.llm.base import (
    INVALID_ARGS_KEY,
    LLMError,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    ToolsUnsupported,
    Usage,
)

_SCHEMA_HINT = "Respond with only a JSON object matching this schema: "


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {INVALID_ARGS_KEY: raw}
    return args if isinstance(args, dict) else {INVALID_ARGS_KEY: raw}


_TOOLS_UNSUPPORTED_PHRASES = (
    "does not support tools",
    "does not support function",
    "tools is not supported",
    "tools are not supported",
    "tool_choice",
    "function calling is not supported",
)


def _mentions_tool_unsupported(message: str) -> bool:
    low = message.lower()
    return any(p in low for p in _TOOLS_UNSUPPORTED_PHRASES)


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _is_connection_error(exc: Exception) -> bool:
    import openai

    return isinstance(exc, openai.APIConnectionError)


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class OpenAICompatLLM:
    def __init__(
        self,
        model: str,
        base_url: str | None,
        api_key: str,
        max_retries: int = 5,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_retries = max_retries
        self._client = client
        self._sleep = sleep

    @property
    def client(self) -> Any:
        if self._client is None:
            import openai

            # retries are handled here so backoff is uniform and testable
            self._client = openai.OpenAI(
                base_url=self.base_url, api_key=self.api_key, max_retries=0
            )
        return self._client

    def _create(self, **kwargs: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:
                status = _status(e)
                retryable = (
                    status == 429
                    or (status is not None and status >= 500)
                    or _is_connection_error(e)
                )
                if not retryable:
                    raise
                if attempt == self.max_retries:
                    raise LLMError(f"LLM request failed after {attempt + 1} attempts: {e}") from e
                self._sleep(2**attempt)
        raise AssertionError("unreachable")

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema},
            }
        try:
            resp = self._create(**kwargs)
        except LLMError:
            raise
        except Exception as e:
            if _status(e) != 400:
                raise LLMError(str(e)) from e
            if tools and _mentions_tool_unsupported(str(e)):
                raise ToolsUnsupported(str(e)) from e
            if json_schema is None:
                raise LLMError(str(e)) from e
            kwargs["response_format"] = {"type": "json_object"}
            kwargs["messages"] = _to_openai_messages(
                [*messages, Message(role="user", content=_SCHEMA_HINT + json.dumps(json_schema))]
            )
            try:
                resp = self._create(**kwargs)
            except LLMError:
                raise
            except Exception as e2:
                raise LLMError(str(e2)) from e2
        return self._parse(resp)

    def _parse(self, resp: Any) -> LLMResponse:
        if not getattr(resp, "choices", None):
            raise LLMError("response contained no choices")
        msg = resp.choices[0].message
        calls = [
            ToolCall(
                id=tc.id, name=tc.function.name, arguments=_parse_arguments(tc.function.arguments)
            )
            for tc in (msg.tool_calls or [])
        ]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=msg.content or "",
            tool_calls=calls,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            model=getattr(resp, "model", None) or self.model,
        )
