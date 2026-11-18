from pathlib import Path

import pytest

from research_agent.llm.base import Message, ReplayMiss, ToolSpec
from research_agent.llm.cache import CachedLLM, cache_key
from research_agent.llm.fake import FakeLLM, fake_text


def test_cache_hit_and_replay(tmp_path: Path) -> None:
    inner = FakeLLM([fake_text("one"), fake_text("two")])
    llm = CachedLLM(inner, tmp_path)
    msgs = [Message(role="user", content="q")]
    first = llm.chat(msgs)
    second = llm.chat(msgs)
    assert not first.cached and second.cached and second.text == "one"
    assert len(inner.calls) == 1
    replay = CachedLLM(FakeLLM([]), tmp_path, replay=True)
    assert replay.chat(msgs).text == "one"
    with pytest.raises(ReplayMiss):
        replay.chat([Message(role="user", content="other")])


def test_cache_file_layout(tmp_path: Path) -> None:
    msgs = [Message(role="user", content="q")]
    key = cache_key("fake", msgs, None, None, 0.2)
    CachedLLM(FakeLLM([fake_text("x")]), tmp_path).chat(msgs)
    assert (tmp_path / key[:2] / f"{key}.json").exists()


def test_cache_key_stable_across_dict_order() -> None:
    a = ToolSpec(name="t", description="d", parameters={"a": 1, "b": {"c": 2, "d": 3}})
    b = ToolSpec(name="t", description="d", parameters={"b": {"d": 3, "c": 2}, "a": 1})
    m = [Message(role="user", content="q")]
    assert cache_key("m", m, [a], {"x": 1, "y": 2}, 0.2) == cache_key(
        "m", m, [b], {"y": 2, "x": 1}, 0.2
    )
    assert cache_key("m", m, [a], None, 0.2) != cache_key("m", m, [a], None, 0.3)


def test_cache_miss_passes_args_to_inner(tmp_path: Path) -> None:
    seen: list[tuple[object, float]] = []

    def respond(msgs: list[Message]) -> object:
        return fake_text("ok")

    inner = FakeLLM([respond])  # type: ignore[list-item]
    orig = inner.chat

    def spy(messages, tools=None, json_schema=None, temperature=0.2):  # type: ignore[no-untyped-def]
        seen.append((json_schema, temperature))
        return orig(messages, tools, json_schema, temperature)

    inner.chat = spy  # type: ignore[method-assign]
    CachedLLM(inner, tmp_path).chat(
        [Message(role="user", content="q")], json_schema={"a": 1}, temperature=0.5
    )
    assert seen == [({"a": 1}, 0.5)]


def test_concurrent_writes_same_key(tmp_path: Path) -> None:
    import threading
    import time

    class Slow:
        model = "fake"

        def chat(self, messages, tools=None, json_schema=None, temperature=0.2):  # type: ignore[no-untyped-def]
            time.sleep(0.05)
            return fake_text("x")

    llm = CachedLLM(Slow(), tmp_path)  # type: ignore[arg-type]
    msgs = [Message(role="user", content="q")]
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def run() -> None:
        try:
            barrier.wait()
            llm.chat(msgs)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert list(tmp_path.rglob("*.tmp")) == []
    assert llm.chat(msgs).cached


def test_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    msgs = [Message(role="user", content="q")]
    key = cache_key("fake", msgs, None, None, 0.2)
    (tmp_path / key[:2]).mkdir()
    (tmp_path / key[:2] / f"{key}.json").write_text("{not json")
    assert CachedLLM(FakeLLM([fake_text("fresh")]), tmp_path).chat(msgs).text == "fresh"


def test_salt_separates_keys_and_empty_salt_is_unchanged(tmp_path: Path) -> None:
    msgs = [Message(role="user", content="q")]
    assert cache_key("m", msgs, None, None, 0.2, "") == cache_key("m", msgs, None, None, 0.2)
    assert cache_key("m", msgs, None, None, 0.2, "repeat-1") != cache_key(
        "m", msgs, None, None, 0.2
    )
    inner = FakeLLM([fake_text("a"), fake_text("b")])
    first = CachedLLM(inner, tmp_path).chat(msgs)
    second = CachedLLM(inner, tmp_path, salt="repeat-1").chat(msgs)
    again = CachedLLM(inner, tmp_path, salt="repeat-1").chat(msgs)
    assert (first.text, second.text) == ("a", "b")
    assert not second.cached and again.cached and again.text == "b"
    replay = CachedLLM(FakeLLM([]), tmp_path, replay=True, salt="repeat-1")
    assert replay.chat(msgs).text == "b"
    with pytest.raises(ReplayMiss):
        CachedLLM(FakeLLM([]), tmp_path, replay=True, salt="repeat-2").chat(msgs)


def test_make_llm_passes_salt(tmp_settings) -> None:  # type: ignore[no-untyped-def]
    from pydantic import SecretStr

    from research_agent.llm.factory import make_llm

    s = tmp_settings.model_copy(
        update={"provider": "openai_compat", "model": "m", "api_key": SecretStr("k")}
    )
    llm = make_llm(s, salt="repeat-2")
    assert isinstance(llm, CachedLLM) and llm.salt == "repeat-2"
