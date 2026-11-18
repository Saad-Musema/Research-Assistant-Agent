from typing import Any

import pytest
from pydantic import BaseModel

from research_agent.crew.base import Budget, BudgetExceeded, ToolAgent, structured_call
from research_agent.crew.messages import AgentTask
from research_agent.crew.tools import (
    Tool,
    ToolContext,
    ToolOutcome,
    ToolRegistry,
    default_registry,
)
from research_agent.llm.base import (
    INVALID_ARGS_KEY,
    LLMError,
    LLMResponse,
    Message,
    ReplayMiss,
    ToolsUnsupported,
)
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.llm.openai_compat import _to_openai_messages
from research_agent.trace.recorder import RunRecorder

TASK = AgentTask(task_id="t1", agent="librarian", instruction="find hopfield")
ACTION = '{"action":"search_library","arguments":{"query":"hopfield"}}'


class Answer(BaseModel):
    value: int


def _unsupported(_: list[Message]) -> LLMResponse:
    raise ToolsUnsupported("no tools")


def _agent(
    llm: FakeLLM,
    budget: Budget | None = None,
    registry: ToolRegistry | None = None,
    tool_names: list[str] | None = None,
) -> tuple[ToolAgent, RunRecorder, Budget]:
    rec = RunRecorder("q", {})
    budget = budget or Budget(max_llm_calls=20, max_tool_steps=20)
    agent = ToolAgent(
        "librarian",
        "You are a librarian.",
        tool_names or ["search_library"],
        llm,
        registry or default_registry(),
        rec,
        budget,
    )
    return agent, rec, budget


def test_json_mode_history_has_no_tool_calls(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([_unsupported, fake_text(ACTION), fake_text('{"final":"done"}')])
    agent, _, _ = _agent(llm)
    agent.run(TASK, tool_ctx)
    history = llm.calls[2]
    assert all(not m.tool_calls and m.role != "tool" for m in history)
    assert history[-1].role == "user" and history[-1].content.startswith(
        "Observation (search_library):"
    )
    wire = _to_openai_messages(history)
    assert not any("tool_calls" in m or m["role"] == "tool" for m in wire)


def test_tools_probe_happens_once_per_run(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([_unsupported, fake_text('{"final":"one"}'), fake_text('{"final":"two"}')])
    agent, rec, budget = _agent(llm)
    assert agent.run(TASK, tool_ctx).summary == "one"
    assert not budget.tools_supported
    assert agent.run(TASK, tool_ctx).summary == "two"
    assert len(llm.calls) == 3
    assert "search_library" in llm.calls[2][0].content
    assert sum(s.kind == "error" for s in rec.run().steps) == 1


def test_llm_error_in_agent_keeps_evidence(tool_ctx: ToolContext) -> None:
    def boom(_: list[Message]) -> LLMResponse:
        raise LLMError("http 500")

    llm = FakeLLM([fake_tool("search_library", query="hopfield"), boom])
    agent, _, _ = _agent(llm)
    res = agent.run(TASK, tool_ctx)
    assert not res.ok and "http 500" in (res.error or "")
    assert res.evidence_ids


def test_replay_miss_propagates_from_agent(tool_ctx: ToolContext) -> None:
    def miss(_: list[Message]) -> LLMResponse:
        raise ReplayMiss("k")

    agent, _, _ = _agent(FakeLLM([miss]))
    with pytest.raises(ReplayMiss):
        agent.run(TASK, tool_ctx)


def test_tool_output_is_truncated_for_the_model(tool_ctx: ToolContext) -> None:
    class NoArgs(BaseModel):
        pass

    def big(_: BaseModel, __: ToolContext) -> ToolOutcome:
        return ToolOutcome("x" * 20000, True)

    reg = ToolRegistry()
    reg.register(Tool("big", "d", NoArgs, big))
    llm = FakeLLM([fake_tool("big"), fake_text("ok")])
    agent, _, _ = _agent(llm, registry=reg, tool_names=["big"])
    agent.run(TASK, tool_ctx)
    sent = llm.calls[1][-1].content
    assert len(sent) < 7000 and sent.endswith("[output truncated]")


def _cached(text: str) -> LLMResponse:
    return LLMResponse(text=text, model="fake", cached=True)


def test_structured_repair_records_one_llm_step_per_call() -> None:
    rec = RunRecorder("q", {})
    budget = Budget(5, 5)
    llm = FakeLLM([_cached("nope"), _cached('{"value": 3}')])
    out = structured_call(llm, rec, budget, "writer", [Message(role="user", content="x")], Answer)
    assert out.value == 3
    run = rec.run()
    assert [s.kind for s in run.steps] == ["llm", "llm"]
    assert run.totals["llm_calls"] == budget.llm_calls == 2
    assert run.totals["cached_calls"] == 2
    assert run.steps[0].output["text"] == "nope"


def test_structured_repair_is_charged_before_the_call() -> None:
    llm = FakeLLM([fake_text("nope"), fake_text('{"value": 1}')])
    with pytest.raises(BudgetExceeded):
        structured_call(
            llm,
            RunRecorder("q", {}),
            Budget(1, 5),
            "w",
            [Message(role="user", content="x")],
            Answer,
        )
    assert len(llm.calls) == 1


def test_overrun_calls_are_counted_without_raising() -> None:
    budget = Budget(0, 5)
    llm = FakeLLM([fake_text("nope"), fake_text('{"value": 1}')])
    out = structured_call(
        llm, RunRecorder("q", {}), budget, "w", [Message(role="user", content="x")], Answer, True
    )
    assert out.value == 1 and budget.llm_calls == 2


def test_json_action_ids_follow_prior_call_count(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([_unsupported, fake_text(ACTION), fake_text(ACTION), fake_text('{"final":"d"}')])
    agent, rec, _ = _agent(llm)
    agent.run(TASK, tool_ctx)
    ids = [s.input["name"] for s in rec.run().steps if s.kind == "tool"]
    assert len(ids) == 2
    # ids live on the in-memory history only; the second action is call_1
    from research_agent.llm.structured import parse_json_action

    assert parse_json_action(ACTION, n_prior_calls=1).id == "call_1"  # type: ignore[union-attr]


def test_invalid_args_do_not_stop_the_loop(tool_ctx: ToolContext) -> None:
    llm = FakeLLM(
        [fake_tool("search_library", **{INVALID_ARGS_KEY: "{oops"}), fake_text("gave up")]
    )
    agent, _, _ = _agent(llm)
    res = agent.run(TASK, tool_ctx)
    assert res.summary == "gave up"
    assert llm.calls[1][-1].content == "ERROR: tool arguments were not valid JSON"


def test_temperature_reaches_every_call(tool_ctx: ToolContext) -> None:
    seen: list[float] = []

    class Spy(FakeLLM):
        def chat(
            self,
            messages: list[Message],
            tools: Any = None,
            json_schema: Any = None,
            temperature: float = 0.2,
        ) -> LLMResponse:
            seen.append(temperature)
            return super().chat(messages, tools, json_schema, temperature)

    llm = Spy([fake_text("done"), fake_text('{"value": 1}')])
    agent, rec, budget = _agent(llm)
    agent.temperature = 0.7
    agent.run(TASK, tool_ctx)
    structured_call(
        llm, rec, budget, "w", [Message(role="user", content="x")], Answer, temperature=0.4
    )
    assert seen == [0.7, 0.4]
