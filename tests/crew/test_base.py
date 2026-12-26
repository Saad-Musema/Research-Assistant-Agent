from research_agent.crew.base import Budget, ToolAgent
from research_agent.crew.messages import AgentTask
from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.base import LLMResponse, Message, ToolsUnsupported
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.trace.recorder import RunRecorder

TASK = AgentTask(task_id="t1", agent="librarian", instruction="find hopfield")


def _agent(
    llm: FakeLLM, budget: Budget | None = None, max_steps: int = 6
) -> tuple[ToolAgent, RunRecorder]:
    rec = RunRecorder("q", {})
    agent = ToolAgent(
        "librarian",
        "You are a librarian.",
        ["search_library", "read_chunk"],
        llm,
        default_registry(),
        rec,
        budget or Budget(max_llm_calls=20, max_tool_steps=20),
        max_steps,
    )
    return agent, rec


def test_tool_agent_runs_tool_then_stops(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([fake_tool("search_library", query="hopfield"), fake_text("found 2")])
    agent, rec = _agent(llm)
    res = agent.run(TASK, tool_ctx)
    assert res.ok and res.evidence_ids and res.summary == "found 2"
    assert [s.kind for s in rec.run().steps] == ["llm", "tool", "llm"]


def test_tool_agent_unknown_tool_is_observation(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([fake_tool("nope"), fake_text("ok")])
    agent, _ = _agent(llm)
    agent.run(TASK, tool_ctx)
    last = llm.calls[1][-1]
    assert last.role == "tool" and last.content.startswith("ERROR:")
    assert llm.calls[1][-2].tool_calls


def test_tool_agent_max_steps(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([fake_tool("search_library", query="x") for _ in range(5)])
    agent, _ = _agent(llm, max_steps=2)
    res = agent.run(TASK, tool_ctx)
    assert res.ok and res.summary.startswith("stopped:")
    assert len(llm.calls) == 2


def test_tool_agent_budget_exceeded(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([fake_tool("search_library", query="hopfield"), fake_text("never")])
    agent, _ = _agent(llm, budget=Budget(max_llm_calls=1, max_tool_steps=5))
    res = agent.run(TASK, tool_ctx)
    assert res.summary.startswith("stopped:") and res.ok
    assert res.evidence_ids
    assert len(llm.calls) == 1


def test_tool_budget_exceeded(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([fake_tool("search_library", query="hopfield")])
    agent, _ = _agent(llm, budget=Budget(max_llm_calls=5, max_tool_steps=0))
    res = agent.run(TASK, tool_ctx)
    assert res.summary.startswith("stopped:") and not res.evidence_ids


def test_tool_agent_json_fallback(tool_ctx: ToolContext) -> None:
    def unsupported(_: list[Message]) -> LLMResponse:
        raise ToolsUnsupported("no tools")

    llm = FakeLLM(
        [
            unsupported,
            fake_text('{"action":"search_library","arguments":{"query":"x"}}'),
            fake_text('{"final":"done"}'),
        ]
    )
    agent, _ = _agent(llm)
    res = agent.run(TASK, tool_ctx)
    assert res.summary == "done" and res.evidence_ids
    assert "search_library" in llm.calls[1][0].content
    assert llm.calls[2][-1].role == "user"


def test_json_fallback_unparseable_reply_is_final(tool_ctx: ToolContext) -> None:
    def unsupported(_: list[Message]) -> LLMResponse:
        raise ToolsUnsupported("no tools")

    agent, _ = _agent(FakeLLM([unsupported, fake_text("plain words")]))
    assert agent.run(TASK, tool_ctx).summary == "plain words"


def test_budget_counters() -> None:
    b = Budget(max_llm_calls=1, max_tool_steps=1)
    b.charge_llm()
    b.charge_tool()
    assert (b.llm_calls, b.tool_steps) == (1, 1)
