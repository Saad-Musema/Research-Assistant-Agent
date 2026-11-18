from research_agent.config import Settings
from research_agent.llm.anthropic_llm import AnthropicLLM
from research_agent.llm.base import LLM
from research_agent.llm.cache import CachedLLM
from research_agent.llm.openai_compat import OpenAICompatLLM


def make_llm(settings: Settings, replay: bool = False, salt: str = "") -> LLM:
    if settings.provider == "fake":
        raise ValueError("fake provider is test-only")
    if not settings.model:
        raise ValueError("RA_MODEL is required")
    if settings.api_key is None:
        raise ValueError("RA_API_KEY is required")
    key = settings.api_key.get_secret_value()
    inner: LLM
    if settings.provider == "anthropic":
        inner = AnthropicLLM(settings.model, key)
    else:
        inner = OpenAICompatLLM(settings.model, settings.base_url, key)
    assert settings.cache_dir is not None
    return CachedLLM(inner, settings.cache_dir, replay=replay, salt=salt)
