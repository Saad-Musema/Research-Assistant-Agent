from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from research_agent.config import Settings
from research_agent.llm.anthropic_llm import AnthropicLLM
from research_agent.llm.base import LLMError, Message, ToolCall, ToolSpec, ToolsUnsupported
from research_agent.llm.cache import CachedLLM
from research_agent.llm.factory import make_llm
from research_agent.llm.openai_compat import OpenAICompatLLM

TOOL = ToolSpec(
    name="search_library", description="d", parameters={"type": "object", "properties": {}}
)


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code


def oa_client(handler: Any) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=handler)))


def oa_response(content: str | None = "hi", tool_calls: list | None = None) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7),
        model="m",
    )


def test_openai_compat_maps_tools() -> None:
    captured: dict[str, Any] = {}

    def create(**kw: Any) -> SimpleNamespace:
        captured.update(kw)
        tc = SimpleNamespace(
            id="c1", function=SimpleNamespace(name="search_library", arguments='{"query": "q"}')
        )
        return oa_response(None, [tc])

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create))
    msgs = [
        Message(role="system", content="s"),
        Message(role="user", content="u"),
        Message(role="assistant", tool_calls=[ToolCall(id="p", name="t", arguments={"a": 1})]),
        Message(role="tool", content="res", tool_call_id="p"),
    ]
    r = llm.chat(msgs, tools=[TOOL])
    assert r.tool_calls == [ToolCall(id="c1", name="search_library", arguments={"query": "q"})]
    assert r.usage.input_tokens == 5 and r.usage.output_tokens == 7
    assert captured["tools"][0]["type"] == "function"
    assert captured["tools"][0]["function"]["name"] == "search_library"
    assert captured["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert captured["messages"][3] == {"role": "tool", "tool_call_id": "p", "content": "res"}


def test_openai_json_schema_and_fallback() -> None:
    formats: list[Any] = []

    def create(**kw: Any) -> SimpleNamespace:
        formats.append(kw["response_format"])
        if kw["response_format"]["type"] == "json_schema":
            raise StatusError(400, "response_format json_schema unsupported")
        return oa_response('{"x": 1}')

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create))
    r = llm.chat([Message(role="user", content="u")], json_schema={"type": "object"})
    assert [f["type"] for f in formats] == ["json_schema", "json_object"]
    assert r.text == '{"x": 1}'


def test_openai_tools_unsupported() -> None:
    def create(**kw: Any) -> SimpleNamespace:
        raise StatusError(400, "this model does not support tools")

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create))
    with pytest.raises(ToolsUnsupported):
        llm.chat([Message(role="user", content="u")], tools=[TOOL])


def test_openai_retries_with_backoff() -> None:
    attempts = {"n": 0}
    sleeps: list[float] = []

    def create(**kw: Any) -> SimpleNamespace:
        attempts["n"] += 1
        if attempts["n"] < 4:
            raise StatusError(429 if attempts["n"] == 1 else 503)
        return oa_response("ok")

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create), sleep=sleeps.append)
    assert llm.chat([Message(role="user", content="u")]).text == "ok"
    assert sleeps == [1, 2, 4]


def test_openai_gives_up_after_max_retries() -> None:
    sleeps: list[float] = []

    def create(**kw: Any) -> SimpleNamespace:
        raise StatusError(500)

    llm = OpenAICompatLLM(
        "m", "http://x", "k", max_retries=2, client=oa_client(create), sleep=sleeps.append
    )
    with pytest.raises(LLMError):
        llm.chat([Message(role="user", content="u")])
    assert sleeps == [1, 2]


def test_openai_non_retryable_raises() -> None:
    def create(**kw: Any) -> SimpleNamespace:
        raise StatusError(401, "bad key")

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create), sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.chat([Message(role="user", content="u")])


def test_anthropic_maps_system_and_tool_result() -> None:
    captured: dict[str, Any] = {}

    def create(**kw: Any) -> SimpleNamespace:
        captured.update(kw)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="hello"),
                SimpleNamespace(
                    type="tool_use", id="tu1", name="search_library", input={"query": "q"}
                ),
            ],
            usage=SimpleNamespace(input_tokens=3, output_tokens=4),
            model="claude-x",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    llm = AnthropicLLM("claude-x", "k", client=client)
    msgs = [
        Message(role="system", content="be brief"),
        Message(role="user", content="u"),
        Message(
            role="assistant",
            content="thinking",
            tool_calls=[ToolCall(id="tu0", name="t", arguments={"a": 1})],
        ),
        Message(role="tool", content="res", tool_call_id="tu0"),
    ]
    r = llm.chat(msgs, tools=[TOOL], json_schema={"type": "object"})
    assert "be brief" in captured["system"]
    assert "Respond with only a JSON object matching this schema" in captured["system"]
    assert all(m["role"] != "system" for m in captured["messages"])
    assert captured["messages"][1]["content"][-1] == {
        "type": "tool_use",
        "id": "tu0",
        "name": "t",
        "input": {"a": 1},
    }
    last = captured["messages"][-1]
    assert last["role"] == "user"
    assert last["content"] == [{"type": "tool_result", "tool_use_id": "tu0", "content": "res"}]
    assert captured["tools"][0]["input_schema"] == TOOL.parameters
    assert r.text == "hello"
    assert r.tool_calls == [ToolCall(id="tu1", name="search_library", arguments={"query": "q"})]
    assert r.usage.output_tokens == 4


def test_factory(tmp_settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fake provider is test-only"):
        make_llm(tmp_settings)
    with pytest.raises(ValueError, match="RA_MODEL"):
        make_llm(Settings(data_dir=tmp_path, provider="openai_compat"))
    with pytest.raises(ValueError, match="RA_API_KEY"):
        make_llm(Settings(data_dir=tmp_path, provider="openai_compat", model="m"))
    s = Settings(
        data_dir=tmp_path, provider="openai_compat", model="m", api_key="k", base_url="http://x"
    )  # type: ignore[arg-type]
    llm = make_llm(s)
    assert isinstance(llm, CachedLLM) and llm.model == "m"
    s2 = Settings(data_dir=tmp_path, provider="anthropic", model="m", api_key="k")  # type: ignore[arg-type]
    assert isinstance(make_llm(s2, replay=True), CachedLLM)


def _tool_call(arguments: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        id="c1", function=SimpleNamespace(name="search_library", arguments=arguments)
    )


@pytest.mark.parametrize("raw", ['{"query": "tru', "null", "[1, 2]"])
def test_openai_malformed_tool_arguments(raw: str) -> None:
    llm = OpenAICompatLLM(
        "m", None, "k", client=oa_client(lambda **kw: oa_response("", [_tool_call(raw)]))
    )
    r = llm.chat([Message(role="user", content="u")], tools=[TOOL])
    assert r.tool_calls == [
        ToolCall(id="c1", name="search_library", arguments={"__invalid_json__": raw})
    ]


def test_openai_empty_choices_is_llm_error() -> None:
    empty = SimpleNamespace(choices=[], usage=None, model="m")
    llm = OpenAICompatLLM("m", None, "k", client=oa_client(lambda **kw: empty))
    with pytest.raises(LLMError):
        llm.chat([Message(role="user", content="u")])


def test_anthropic_non_dict_tool_input() -> None:
    def create(**kw: Any) -> SimpleNamespace:
        block = SimpleNamespace(type="tool_use", id="tu1", name="search_library", input='{"q": ')
        return SimpleNamespace(
            content=[block],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            model="claude-x",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    llm = AnthropicLLM("claude-x", "k", client=client)
    r = llm.chat([Message(role="user", content="u")], tools=[TOOL])
    assert r.tool_calls[0].arguments == {"__invalid_json__": '{"q": '}


def test_openai_400_mentioning_tool_role_is_not_tools_unsupported() -> None:
    def create(**kw: Any) -> SimpleNamespace:
        raise StatusError(400, "messages with role 'tool' must follow a message with tool_calls")

    llm = OpenAICompatLLM("m", "http://x", "k", client=oa_client(create))
    with pytest.raises(LLMError) as exc:
        llm.chat([Message(role="user", content="u")], tools=[TOOL])
    assert not isinstance(exc.value, ToolsUnsupported)


def test_anthropic_skips_empty_assistant_turn() -> None:
    from research_agent.llm.anthropic_llm import _to_anthropic

    _, out = _to_anthropic(
        [
            Message(role="user", content="u"),
            Message(role="assistant", content=""),
            Message(role="user", content="v"),
        ]
    )
    assert all(m["role"] != "assistant" for m in out)


def test_anthropic_retries_without_temperature() -> None:
    import anthropic

    class Rejected(anthropic.BadRequestError):
        def __init__(self, message: str) -> None:
            Exception.__init__(self, message)

    calls: list[dict[str, Any]] = []

    def create(**kw: Any) -> SimpleNamespace:
        calls.append(dict(kw))
        if "temperature" in kw:
            raise Rejected("temperature is deprecated for this model")
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            model="claude-x",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    r = AnthropicLLM("claude-x", "k", client=client).chat([Message(role="user", content="u")])
    assert r.text == "ok"
    assert "temperature" in calls[0] and "temperature" not in calls[1]


def test_factory_replay_needs_model_but_no_key(tmp_path: Path) -> None:
    from research_agent.llm.base import ReplayMiss

    s = Settings(data_dir=tmp_path, provider="openai_compat", model="m")
    llm = make_llm(s, replay=True)
    assert isinstance(llm, CachedLLM) and llm.model == "m"
    with pytest.raises(ReplayMiss):
        llm.chat([Message(role="user", content="u")])
    with pytest.raises(ValueError, match="RA_MODEL"):
        make_llm(Settings(data_dir=tmp_path, provider="openai_compat"), replay=True)
