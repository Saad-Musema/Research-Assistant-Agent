import pytest

from research_agent.llm.base import LLMResponse, Message
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool


def test_fake_pops_in_order_and_records() -> None:
    llm = FakeLLM([fake_text("a"), fake_tool("t", q=1), lambda msgs: fake_text(str(len(msgs)))])
    msgs = [Message(role="user", content="hi")]
    assert llm.chat(msgs).text == "a"
    r = llm.chat(msgs)
    assert r.tool_calls[0].name == "t" and r.tool_calls[0].arguments == {"q": 1}
    assert llm.chat(msgs).text == "1"
    assert len(llm.calls) == 3
    assert isinstance(r, LLMResponse)


def test_fake_exhausted() -> None:
    llm = FakeLLM([])
    with pytest.raises(AssertionError, match="FakeLLM script exhausted"):
        llm.chat([Message(role="user", content="hi")])
