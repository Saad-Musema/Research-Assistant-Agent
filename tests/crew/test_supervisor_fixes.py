import json
from typing import Any

import pytest

from research_agent.config import Settings
from research_agent.crew.supervisor import Crew
from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.base import LLMError, LLMResponse, Message, ReplayMiss
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.trace.recorder import RunRecorder
from tests.crew.test_supervisor import (
    QUESTION,
    draft,
    gather,
    handoffs,
    plan,
    run_crew,
    steps,
    verdict,
)


def boom(_: list[Message]) -> LLMResponse:
    raise LLMError("http 500")


def miss(_: list[Message]) -> LLMResponse:
    raise ReplayMiss("k")


def test_writer_llm_error_yields_refused_brief(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    brief, _, _ = run_crew([plan(), *gather(), boom], tool_ctx, tmp_settings)
    assert brief.status == "refused"
    assert brief.answer_markdown.startswith("The crew could not compose an answer (LLMError)")
    assert brief.gaps == [QUESTION]


def test_critic_llm_error_yields_partial(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    settings = tmp_settings.model_copy(update={"max_corrections": 0})
    brief, _, _ = run_crew([plan(), *gather(), draft(), boom], tool_ctx, settings)
    assert brief.status == "partial"
    assert brief.unsupported_claims == ["They store patterns."]


def test_gather_agent_llm_error_does_not_abort(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    brief, rec, _ = run_crew([plan(), boom], tool_ctx, tmp_settings)
    assert brief.status == "refused"
    assert handoffs(rec) == ["librarian", "writer", "critic"]
    assert steps(rec, "handoff")[0].output["ok"] is False


def test_analyst_llm_error_skips_comparison(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [
        plan(comparison=True),
        fake_tool("search_library", query="hopfield forgetting attention"),
        fake_text("found"),
        boom,
        draft(),
        verdict(True),
    ]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert brief.comparison == [] and brief.status == "supported"
    assert handoffs(rec) == ["librarian", "analyst", "writer", "critic"]


@pytest.mark.parametrize("position", [0, 1, 3])
def test_replay_miss_propagates(
    tool_ctx: ToolContext, tmp_settings: Settings, position: int
) -> None:
    script: list[Any] = [plan(), *gather(), draft(), verdict(True)]
    script[position] = miss
    with pytest.raises(ReplayMiss):
        run_crew(script, tool_ctx, tmp_settings)


def test_tool_budget_exhaustion_stops_gathering(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    subs = [
        {"id": "q1", "text": "first", "route": "library"},
        {"id": "q2", "text": "second", "route": "library"},
    ]
    two = fake_text(json.dumps({"sub_questions": subs}))
    settings = tmp_settings.model_copy(update={"max_tool_steps": 1})
    script = [two, *gather(), draft(), verdict(True)]
    brief, rec, llm = run_crew(script, tool_ctx, settings)
    assert handoffs(rec) == ["librarian", "writer", "critic"]
    assert len(llm.calls) == len(script)
    assert brief.status == "supported"


def test_overrun_writer_calls_are_counted(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    settings = tmp_settings.model_copy(update={"max_llm_calls": 3})
    _, rec, _ = run_crew([plan(), *gather(), draft()], tool_ctx, settings)
    assert rec.run().totals["llm_calls"] == 4


def test_reused_ctx_starts_each_run_empty(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    sizes: list[int] = []

    def spy_plan(_: list[Message]) -> LLMResponse:
        sizes.append(len(tool_ctx.evidence.all()))
        return plan()

    tool_ctx.ingested.append("old")
    crew = Crew(
        FakeLLM(
            [
                spy_plan,
                *gather(),
                draft(),
                verdict(True),
                spy_plan,
                *gather(),
                draft(),
                verdict(True),
            ]
        ),
        default_registry(),
        tool_ctx,
        tmp_settings,
    )
    crew.run(QUESTION, RunRecorder(QUESTION, {}))
    assert tool_ctx.ingested == []
    second = crew.run(QUESTION, RunRecorder(QUESTION, {}))
    assert sizes == [0, 0]
    assert [c.eid for c in second.citations] == ["E1"]


def test_settings_temperature_reaches_every_call(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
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

    settings = tmp_settings.model_copy(update={"temperature": 0.9})
    llm = Spy([plan(), *gather(), draft(), verdict(True)])
    Crew(llm, default_registry(), tool_ctx, settings).run(QUESTION, RunRecorder(QUESTION, {}))
    assert seen and set(seen) == {0.9}


def test_brief_records_raw_cited_eids_before_filtering(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    settings = tmp_settings.model_copy(update={"max_corrections": 0})
    brief, _, _ = run_crew([plan(), *gather(), draft("E17"), verdict(True)], tool_ctx, settings)
    assert brief.cited_eids_raw == ["E17"]
    assert brief.citations == []
    assert brief.degraded_reason is None


def test_brief_degraded_reason_names_failed_stages(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    brief, _, _ = run_crew([plan(), *gather(), boom], tool_ctx, tmp_settings)
    assert brief.degraded_reason == "writer: LLMError"
    settings = tmp_settings.model_copy(update={"max_corrections": 0})
    brief, _, _ = run_crew([plan(), *gather(), draft(), boom], tool_ctx, settings)
    assert brief.degraded_reason == "critic: LLMError"
    assert brief.cited_eids_raw == ["E1"]
