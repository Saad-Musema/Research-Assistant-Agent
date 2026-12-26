import pytest
from pydantic import BaseModel

from research_agent.llm.base import LLMError, Message
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.llm.structured import chat_structured, extract_json, parse_json_action


class M(BaseModel):
    x: int


def test_extract_json_from_fenced() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_nested_braces() -> None:
    text = 'noise {"a": {"b": [1, {"c": "}"}]}} trailing {"z": 1}'
    assert extract_json(text) == {"a": {"b": [1, {"c": "}"}]}}


def test_extract_json_none() -> None:
    assert extract_json("no json here") is None
    assert extract_json("{broken") is None


def test_chat_structured_repairs_once() -> None:
    llm = FakeLLM([fake_text("not json"), fake_text('{"x": 3}')])
    out = chat_structured(llm, [Message(role="user", content="go")], M)
    assert out == M(x=3)
    assert len(llm.calls[1]) == len(llm.calls[0]) + 2
    assert "JSON" in llm.calls[1][-1].content


def test_chat_structured_repair_contains_validation_error() -> None:
    llm = FakeLLM([fake_text('{"x": "abc"}'), fake_text('{"x": 1}')])
    chat_structured(llm, [Message(role="user", content="go")], M)
    assert "valid integer" in llm.calls[1][-1].content


def test_chat_structured_fails_after_repair() -> None:
    llm = FakeLLM([fake_text("bad"), fake_text("still bad")])
    with pytest.raises(LLMError):
        chat_structured(llm, [Message(role="user", content="go")], M)


def test_parse_json_action() -> None:
    call = parse_json_action(
        '```json\n{"action": "search_library", "arguments": {"query": "q"}}\n```'
    )
    assert call is not None
    assert call.name == "search_library"
    assert call.arguments == {"query": "q"}
    assert parse_json_action('{"final": "done"}') is None
    assert parse_json_action("plain") is None


def test_chat_structured_on_response_called_for_initial_and_repair() -> None:
    seen: list[str] = []
    llm = FakeLLM([fake_text("not json"), fake_text('{"x": 3}')])
    chat_structured(
        llm, [Message(role="user", content="go")], M, on_response=lambda r: seen.append(r.text)
    )
    assert seen == ["not json", '{"x": 3}']


def test_parse_json_action_ids_are_deterministic() -> None:
    text = '{"action": "search_library", "arguments": {}}'
    a, b = parse_json_action(text), parse_json_action(text)
    assert a is not None and b is not None and a.id == b.id == "call_0"
    c = parse_json_action(text, n_prior_calls=3)
    assert c is not None and c.id == "call_3"
