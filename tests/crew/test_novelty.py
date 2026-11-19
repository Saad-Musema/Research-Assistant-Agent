import json
from typing import Any

from research_agent.crew.base import Budget
from research_agent.crew.novelty import NoveltyCritic
from research_agent.crew.plan_messages import Direction
from research_agent.crew.tools import ToolContext
from research_agent.llm.base import LLMError
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder


def _direction() -> Direction:
    return Direction(
        id="d1",
        title="Hopfield storage",
        summary="s",
        hypothesis="h",
        falsifying_experiment="f",
        smallest_experiment="m",
        baselines=[],
        metrics=[],
        ablations=[],
        confounds=[],
        eids=["E1"],
    )


def _queries(*qs: str) -> Any:
    return fake_text(json.dumps({"queries": list(qs)}))


def _judge(**kw: Any) -> Any:
    body = {"verdict": "incremental", "reason": "close", "eids": ["E1"], "prior_work": []}
    return fake_text(json.dumps({**body, **kw}))


def _critic(
    script: list[Any], arxiv: bool = True
) -> tuple[NoveltyCritic, FakeLLM, RunRecorder, Budget]:
    llm = FakeLLM(script)
    rec = RunRecorder("q", {})
    budget = Budget(10, 10)
    return NoveltyCritic(llm, rec, budget, 0.2, arxiv), llm, rec, budget


def test_novelty_runs_searches_in_code_and_records_tool_steps(tool_ctx: ToolContext) -> None:
    critic, llm, rec, budget = _critic([_queries("hopfield storage", "replay"), _judge()])
    novelty, prior = critic.check(_direction(), tool_ctx)
    assert len(llm.calls) == 2 and budget.llm_calls == 2
    assert novelty.verdict == "incremental" and prior == []
    steps = [s for s in rec.run().steps if s.kind == "tool"]
    assert [(s.agent, s.input["name"]) for s in steps] == [
        ("novelty", "search_library"),
        ("novelty", "search_arxiv"),
        ("novelty", "search_library"),
        ("novelty", "search_arxiv"),
    ]
    assert steps[0].input["arguments"]["query"] == "hopfield storage"
    assert all(isinstance(s.output, str) and s.output for s in steps)
    assert {e.source for e in tool_ctx.evidence.all()} == {"library", "arxiv"}


def test_judge_sees_only_retrieved_evidence_and_direction(tool_ctx: ToolContext) -> None:
    tool_ctx.evidence.add_abstract(next(iter(tool_ctx.arxiv.papers.values()))[0])  # type: ignore[attr-defined]
    before = {e.eid for e in tool_ctx.evidence.all()}
    critic, llm, _, _ = _critic([_queries("hopfield"), _judge()], arxiv=False)
    critic.check(_direction(), tool_ctx)
    sent = llm.calls[1][-1].content
    assert "Hopfield storage" in sent and '<evidence id="E' in sent
    assert "Predictive Coding Survey" not in sent
    assert before == {"E1"}


def test_novelty_scope_set_from_flag_not_model(tool_ctx: ToolContext) -> None:
    critic, _, rec, _ = _critic([_queries("hopfield"), _judge(scope="library+arxiv")], arxiv=False)
    novelty, _ = critic.check(_direction(), tool_ctx)
    assert novelty.scope == "library"
    assert {s.input["name"] for s in rec.run().steps if s.kind == "tool"} == {"search_library"}
    critic, _, _, _ = _critic([_queries("hopfield"), _judge(scope="library")], arxiv=True)
    assert critic.check(_direction(), tool_ctx)[0].scope == "library+arxiv"


def test_novelty_no_evidence_returns_novel_without_judge(tool_ctx: ToolContext) -> None:
    class Empty:
        def search(self, *a: Any, **k: Any) -> list[Any]:
            return []

    tool_ctx.retriever = Empty()  # type: ignore[assignment]
    critic, llm, _, budget = _critic([_queries("zzz")], arxiv=False)
    novelty, prior = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "novel" and novelty.reason == "no related work retrieved"
    assert novelty.scope == "library" and prior == []
    assert len(llm.calls) == 1 and budget.llm_calls == 1


def test_novelty_all_searches_failing_is_not_novel(tool_ctx: ToolContext) -> None:
    class Boom:
        def search(self, *a: Any, **k: Any) -> list[Any]:
            raise RuntimeError("down")

    tool_ctx.retriever = Boom()  # type: ignore[assignment]
    critic, llm, rec, _ = _critic([_queries("zzz")], arxiv=False)
    novelty, _ = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental" and novelty.reason.startswith("not verified")
    assert len(llm.calls) == 1
    assert [s.kind for s in rec.run().steps if s.kind != "llm"] == ["tool"]


def test_novelty_judge_error_is_conservative(tool_ctx: ToolContext) -> None:
    def boom(_: Any) -> Any:
        raise LLMError("provider down")

    critic, _, _, _ = _critic([_queries("hopfield"), boom], arxiv=False)
    novelty, prior = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental"
    assert novelty.reason.startswith("not verified")
    assert novelty.scope == "library" and novelty.eids == [] and prior == []


def test_novelty_budget_exhaustion_is_conservative(tool_ctx: ToolContext) -> None:
    llm = FakeLLM([_queries("hopfield")])
    critic = NoveltyCritic(llm, RunRecorder("q", {}), Budget(1, 5), 0.2, False)
    novelty, _ = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental" and novelty.reason.startswith("not verified")


def test_prior_work_with_unknown_eids_dropped(tool_ctx: ToolContext) -> None:
    prior = [
        {"eids": ["E1"], "how_it_differs": "good"},
        {"eids": ["E1", "E99"], "how_it_differs": "bad"},
        {"eids": ["E99"], "how_it_differs": "ghost"},
    ]
    critic, _, _, _ = _critic(
        [_queries("hopfield"), _judge(eids=["E1", "E99"], prior_work=prior)], arxiv=False
    )
    novelty, kept = critic.check(_direction(), tool_ctx)
    assert [p.how_it_differs for p in kept] == ["good"]
    assert kept[0].doc_id == tool_ctx.evidence.get("E1").doc_id  # type: ignore[union-attr]
    assert novelty.eids == ["E1"]


def test_queries_capped_at_two(tool_ctx: ToolContext) -> None:
    critic, _, rec, _ = _critic([_queries("a", "b", "c"), _judge()], arxiv=False)
    critic.check(_direction(), tool_ctx)
    assert len([s for s in rec.run().steps if s.kind == "tool"]) == 2
