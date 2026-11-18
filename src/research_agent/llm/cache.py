import hashlib
import json
import os
from pathlib import Path
from typing import Any

from research_agent.llm.base import LLM, LLMResponse, Message, ReplayMiss, ToolSpec


def cache_key(
    model: str,
    messages: list[Message],
    tools: list[ToolSpec] | None,
    json_schema: dict[str, Any] | None,
    temperature: float,
) -> str:
    payload = [
        model,
        [m.model_dump(mode="json") for m in messages],
        [t.model_dump(mode="json") for t in tools] if tools else None,
        json_schema,
        temperature,
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class CachedLLM:
    def __init__(self, inner: LLM, cache_dir: Path, replay: bool = False) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.replay = replay

    @property
    def model(self) -> str:
        return self.inner.model

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        key = cache_key(self.model, messages, tools, json_schema, temperature)
        path = self._path(key)
        if path.exists():
            resp = LLMResponse.model_validate_json(path.read_text())
            return resp.model_copy(update={"cached": True})
        if self.replay:
            raise ReplayMiss(key)
        resp = self.inner.chat(messages, tools=tools, json_schema=json_schema, temperature=temperature)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(resp.model_copy(update={"cached": False}).model_dump_json())
        os.replace(tmp, path)
        return resp
