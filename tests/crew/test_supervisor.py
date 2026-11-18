import json

from research_agent.config import Settings
from research_agent.crew.messages import Brief
from research_agent.crew.supervisor import Crew
from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.base import LLMResponse
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.trace.recorder import RunRecorder, Step

QUESTION = "What do Hopfield networks store?"


def plan(route: str = "library", comparison: bool = False) -> LLMResponse:
    body = {
        "sub_questions": [{"id": "q1", "text": QUESTION, "route": route}],
        "needs_comparison": comparison,
    }
    return fake_text(json.dumps(body))


def draft(eid: str = "E1") -> LLMResponse:
    body = {
        "answer_markdown": f"Hopfield networks store patterns [{eid}].",
        "claims": [{"text": "They store patterns.", "eids": [eid]}],
        "gaps": [],
    }
    return fake_text(json.dumps(body))


def verdict(supported: bool, follow_up: str | None = None) -> LLMResponse:
    v = {"claim": "They store patterns.", "supported": supported, "reason": "r"}
    if follow_up:
        v["follow_up_query"] = follow_up
    return fake_text(json.dumps({"verdicts": [v]}))


def gather() -> list[LLMResponse]:
    return [fake_tool("search_library", query="hopfield patterns"), fake_text("found it")]


def run_crew(
    script: list[LLMResponse], ctx: ToolContext, settings: Settings
) -> tuple[Brief, RunRecorder, FakeLLM]:
    llm = FakeLLM(script)
    rec = RunRecorder(QUESTION, {})
    brief = Crew(llm, default_registry(), ctx, settings).run(QUESTION, rec)
    return brief, rec, llm


def handoffs(rec: RunRecorder) -> list[str]:
    return [s.agent for s in rec.run().steps if s.kind == "handoff"]


def steps(rec: RunRecorder, kind: str) -> list[Step]:
    return [s for s in rec.run().steps if s.kind == kind]


def test_crew_library_happy_path(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [plan(), *gather(), draft(), verdict(True)]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert brief.status == "supported"
    assert [c.eid for c in brief.citations] == ["E1"]
    assert brief.unsupported_claims == []
    assert handoffs(rec) == ["librarian", "writer", "critic"]
    assert steps(rec, "final")[0].output["status"] == "supported"
    assert [s.input["task_id"] for s in steps(rec, "handoff")] == ["t1", "t2", "t3"]


def test_crew_arxiv_route_runs_scout_then_librarian(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    script = [
        plan("arxiv"),
        fake_tool("ingest_arxiv", arxiv_id="2402.00002"),
        fake_text("ingested"),
        *gather(),
        draft(),
        verdict(True),
    ]
    _, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert handoffs(rec) == ["scout", "librarian", "writer", "critic"]


def test_crew_both_route_runs_librarian_then_scout(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    script = [plan("both"), *gather(), fake_text("nothing to ingest"), draft(), verdict(True)]
    _, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert handoffs(rec) == ["librarian", "scout", "writer", "critic"]


def test_crew_arxiv_disabled_rewrites_route(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    tool_ctx.arxiv_enabled = False
    script = [plan("arxiv"), *gather(), draft(), verdict(True)]
    _, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert "scout" not in handoffs(rec)
    assert steps(rec, "plan")[0].output["sub_questions"][0]["route"] == "library"


def test_crew_correction_round(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [
        plan(),
        *gather(),
        draft(),
        verdict(False, "x"),
        fake_tool("search_library", query="x"),
        fake_text("more"),
        draft(),
        verdict(True),
    ]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert handoffs(rec) == ["librarian", "writer", "critic", "librarian", "writer", "critic"]
    assert "Query hint: x" in steps(rec, "handoff")[3].input["instruction"]
    assert brief.status == "supported"


def test_crew_correction_is_bounded(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [
        plan(),
        *gather(),
        draft(),
        verdict(False, "x"),
        fake_text("nothing new"),
        draft(),
        verdict(False, "y"),
    ]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert handoffs(rec).count("writer") == 2
    assert brief.status == "partial"
    assert brief.unsupported_claims == ["They store patterns."]


def test_crew_budget_exhaustion_still_writes(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    settings = tmp_settings.model_copy(update={"max_llm_calls": 3})
    script = [plan(), *gather(), draft()]
    brief, rec, _ = run_crew(script, tool_ctx, settings)
    assert "writer" in handoffs(rec)
    assert brief.status == "partial"
    assert brief.answer_markdown.startswith("Hopfield")


def test_crew_plan_failure_falls_back(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [fake_text("not json"), fake_text("still not json"), *gather(), draft(), verdict(True)]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    out = steps(rec, "plan")[0].output
    assert out["sub_questions"][0]["route"] == "library" and "fallback" in out
    assert brief.status == "supported"


def test_crew_unanswerable_refuses(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    brief, rec, llm = run_crew([plan(), fake_text("nothing relevant")], tool_ctx, tmp_settings)
    assert brief.status == "refused" and brief.citations == []
    assert len(llm.calls) == 2
    assert handoffs(rec) == ["librarian", "writer", "critic"]


def test_crew_empty_library_without_arxiv_skips_planning(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    tool_ctx.arxiv_enabled = False
    tool_ctx.store.count_chunks = lambda: 0  # type: ignore[method-assign]
    brief, rec, llm = run_crew([], tool_ctx, tmp_settings)
    assert brief.status == "refused" and llm.calls == []
    assert handoffs(rec) == ["writer", "critic"]
    assert not steps(rec, "plan")


def test_crew_comparison_runs_analyst_with_two_docs(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    rows = {"rows": [{"paper": "A", "method": "m", "data": "d", "result": "r", "eids": ["E1"]}]}
    script = [
        plan(comparison=True),
        fake_tool("search_library", query="hopfield forgetting attention"),
        fake_text("found"),
        fake_text(json.dumps(rows)),
        draft(),
        verdict(True),
    ]
    brief, rec, _ = run_crew(script, tool_ctx, tmp_settings)
    assert handoffs(rec) == ["librarian", "analyst", "writer", "critic"]
    assert [r.paper for r in brief.comparison] == ["A"]
