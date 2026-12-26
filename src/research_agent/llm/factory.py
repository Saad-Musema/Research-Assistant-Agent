from typing import Any

from research_agent.config import Settings
from research_agent.llm.anthropic_llm import AnthropicLLM
from research_agent.llm.base import LLM, LLMResponse, Message, ReplayMiss, ToolSpec
from research_agent.llm.cache import CachedLLM
from research_agent.llm.openai_compat import OpenAICompatLLM


class _ReplayOnly:
    """Stands in for the provider client when serving from the cache alone."""

    def __init__(self, model: str) -> None:
        self.model = model

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise ReplayMiss("no network client in replay mode")


def make_llm(settings: Settings, replay: bool = False, salt: str = "") -> LLM:
    if settings.provider == "fake":
        raise ValueError("fake provider is test-only")
    if not settings.model:
        raise ValueError("RA_MODEL is required")
    inner: LLM
    if replay:
        inner = _ReplayOnly(settings.model)
    elif settings.api_key is None:
        raise ValueError("RA_API_KEY is required")
    elif settings.provider == "anthropic":
        inner = AnthropicLLM(settings.model, settings.api_key.get_secret_value())
    else:
        inner = OpenAICompatLLM(
            settings.model, settings.base_url, settings.api_key.get_secret_value()
        )
    assert settings.cache_dir is not None
    return CachedLLM(inner, settings.cache_dir, replay=replay, salt=salt)
