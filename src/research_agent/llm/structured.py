import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from research_agent.llm.base import LLM, LLMError, LLMResponse, Message, ToolCall


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first balanced, parseable `{...}` object in text."""
    start = text.find("{")
    while start != -1:
        end = _balanced_end(text, start)
        if end is not None:
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                return obj
        start = text.find("{", start + 1)
    return None


def _balanced_end(text: str, start: int) -> int | None:
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _validate[T: BaseModel](text: str, schema: type[T]) -> tuple[T | None, str]:
    obj = extract_json(text)
    if obj is None:
        return None, "no JSON object found in the reply"
    try:
        return schema.model_validate(obj), ""
    except ValidationError as e:
        return None, str(e)


def chat_structured[T: BaseModel](
    llm: LLM,
    messages: list[Message],
    schema: type[T],
    temperature: float = 0.2,
    *,
    on_response: Callable[[LLMResponse], None] | None = None,
) -> T:
    json_schema = schema.model_json_schema()
    resp = llm.chat(messages, json_schema=json_schema, temperature=temperature)
    if on_response:
        on_response(resp)
    parsed, err = _validate(resp.text, schema)
    if parsed is not None:
        return parsed
    repair = [
        *messages,
        Message(role="assistant", content=resp.text),
        Message(
            role="user",
            content=(
                f"Your reply was invalid: {err}\n"
                "Respond again with only a valid JSON object matching the schema."
            ),
        ),
    ]
    resp = llm.chat(repair, json_schema=json_schema, temperature=temperature)
    if on_response:
        on_response(resp)
    parsed, err = _validate(resp.text, schema)
    if parsed is None:
        raise LLMError(f"structured output failed after repair: {err}")
    return parsed


def parse_json_action(text: str, n_prior_calls: int = 0) -> ToolCall | None:
    """Parse `{"action": name, "arguments": {...}}`; `{"final": ...}` yields None.

    The call id is `call_<n_prior_calls>` so cache keys stay stable across runs.
    """
    obj = extract_json(text)
    if obj is None or not isinstance(obj.get("action"), str):
        return None
    args = obj.get("arguments")
    return ToolCall(
        id=f"call_{n_prior_calls}",
        name=obj["action"],
        arguments=args if isinstance(args, dict) else {},
    )
