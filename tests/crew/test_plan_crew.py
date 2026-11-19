import json
from typing import Any

import pytest

from research_agent.config import Settings
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Brief
from research_agent.crew.plan_crew import PlanCrew
from research_agent.crew.plan_messages import ResearchPlan
from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.base import LLMError, LLMResponse, ReplayMiss
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.plans.store import PlanStore
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Evidence

GOAL = "Where can Hopfield storage be improved?"


def _dir(title: str, eids: list[str]) -> dict[str, object]:
    return {
        "title": title,
        "summary": "s",
        "hypothesis": "h",
        "falsifying_experiment": "f",
        "smallest_experiment": "m",
        "baselines": ["b"],
        "metrics": ["acc"],
        "ablations": [],
        "confounds": [],
        "eids": eids,
    }


def proposals(n: int, eids: list[str] | None = None) -> LLMResponse:
    return fake_text(json.dumps({"directions": [_dir(f"t{i}", eids or ["E1"]) for i in range(n)]}))


def queries() -> LLMResponse:
    return fake_text(json.dumps({"queries": ["hopfield storage"]}))


def judge() -> LLMResponse:
    body = {"verdict": "incremental", "reason": "close", "eids": [], "prior_work": []}
    return fake_text(json.dumps(body))


def novelty_calls(n: int) -> list[LLMResponse]:
    return [x for _ in range(n) for x in (queries(), judge())]


def source_brief(ctx: ToolContext) -> Brief:
    chunk = ctx.store.all_chunks()[0]
    meta = ctx.store.get_doc(chunk.doc_id)
    assert meta is not None
    lib = EvidenceStore().add_chunk(chunk, meta)
    arxiv = Evidence("E7", "arxiv:2401.1:abstract", "arxiv:2401.1", "Old", None, "abs", "arxiv")
    return Brief(
        run_id="run-src",
        question="q",
        answer_markdown="a",
        status="supported",
        citations=[lib, arxiv],
    )


def run_plan(
    script: list[Any],
    ctx: ToolContext,
    settings: Settings,
    briefs: list[Brief] | None = None,
) -> tuple[ResearchPlan, FakeLLM, RunRecorder, PlanCrew]:
    llm = FakeLLM(script)
    rec = RunRecorder(GOAL, {})
    crew = PlanCrew(llm, default_registry(), ctx, settings)
    return crew.run(GOAL, rec, briefs or []), llm, rec, crew


def test_from_run_skips_gather_llm_calls(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    script = [proposals(3, ["E1", "E2"]), *novelty_calls(3)]
    plan, llm, _, _ = run_plan(script, tool_ctx, tmp_settings, [source_brief(tool_ctx)])
    assert len(llm.calls) == 1 + 2 * 3
    assert plan.source_run_ids == ["run-src"]
    assert all(d.novelty is not None for d in plan.directions)
    assert plan.degraded_reason is None
    # E-ids are fresh per run: the source run's E7 is not reused
    assert [e.eid for e in plan.evidence if e.source == "arxiv"] == ["E2"]


def test_plan_without_source_runs_gathers_first(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    sub = {"id": "q1", "text": GOAL, "route": "library"}
    planner = fake_text(json.dumps({"sub_questions": [sub], "needs_comparison": False}))
    gather = [fake_tool("search_library", query="hopfield"), fake_text("found")]
    script = [planner, *gather, proposals(1), *novelty_calls(1)]
    plan, llm, rec, _ = run_plan(script, tool_ctx, tmp_settings)
    assert len(llm.calls) == 6  # planner, 2 gather, strategist, 2 novelty
    assert len(plan.directions) == 1 and plan.source_run_ids == []
    kinds = [s.kind for s in rec.run().steps]
    assert kinds.index("plan") < kinds.index("final")
    assert plan.evidence


def test_budget_exhaustion_marks_unchecked_directions(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    settings = tmp_settings.model_copy(update={"plan_max_llm_calls": 5})
    script = [proposals(3), *novelty_calls(2)]
    plan, llm, _, _ = run_plan(script, tool_ctx, settings, [source_brief(tool_ctx)])
    assert len(llm.calls) == 5
    assert [d.novelty is None for d in plan.directions] == [False, False, True]
    assert plan.degraded_reason == "budget exhausted before novelty check of d3"


def test_zero_valid_directions_saves_degraded_plan_without_novelty_calls(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    script = [proposals(2, eids=["E99"])]
    plan, llm, _, crew = run_plan(script, tool_ctx, tmp_settings, [source_brief(tool_ctx)])
    assert plan.directions == [] and len(llm.calls) == 1
    assert plan.degraded_reason and "no valid directions" in plan.degraded_reason
    assert crew.plan_path is not None and crew.plan_path.is_file()


def test_plan_saved_and_evidence_resolves_all_cited_eids(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    body = {
        "verdict": "incremental",
        "reason": "r",
        "eids": ["E1"],
        "prior_work": [{"eids": ["E1"], "how_it_differs": "x"}],
    }
    script = [proposals(1), queries(), fake_text(json.dumps(body))]
    plan, _, rec, crew = run_plan(script, tool_ctx, tmp_settings, [source_brief(tool_ctx)])
    assert crew.plan_path is not None and crew.plan_path.is_file()
    assert PlanStore(crew.plan_path.parent).get(plan.plan_id) == plan
    have = {e.eid for e in plan.evidence}
    cited: set[str] = set()
    for d in plan.directions:
        assert d.novelty is not None
        cited |= set(d.eids) | set(d.novelty.eids) | {e for p in d.prior_work for e in p.eids}
    assert cited and cited <= have
    final = [s for s in rec.run().steps if s.kind == "final"]
    assert len(final) == 1 and final[0].output["plan_id"] == plan.plan_id


def test_replay_miss_propagates(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    def miss(_: Any) -> Any:
        raise ReplayMiss("no recording")

    with pytest.raises(ReplayMiss):
        run_plan([miss], tool_ctx, tmp_settings, [source_brief(tool_ctx)])


def test_strategist_failure_degrades_instead_of_crashing(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    def boom(_: Any) -> Any:
        raise LLMError("down")

    plan, _, _, _ = run_plan([boom], tool_ctx, tmp_settings, [source_brief(tool_ctx)])
    assert plan.directions == []
    assert plan.degraded_reason and "strategist" in plan.degraded_reason


def test_add_evidence_dedupes_and_assigns_new_eid() -> None:
    store = EvidenceStore()
    old = Evidence("E9", "c1", "d", "T", None, "x", "arxiv")
    a = store.add_evidence(old)
    assert a.eid == "E1" and store.add_evidence(old) is a and len(store.all()) == 1


def _services(settings: Settings) -> Any:
    from research_agent.app import build_services
    from research_agent.arxiv_client import FakeArxivClient
    from research_agent.retrieval.embedders import HashEmbedder

    return build_services(settings, embedder=HashEmbedder(), arxiv=FakeArxivClient({}))


def test_make_plan_unknown_run_raises(tmp_settings: Settings) -> None:
    from research_agent.app import make_plan

    with pytest.raises(ValueError, match="No run nope"):
        make_plan(
            tmp_settings,
            GOAL,
            llm=FakeLLM([]),
            services=_services(tmp_settings),
            source_run_ids=["nope"],
        )


def test_make_plan_from_run_saves_plan_and_trace(tmp_settings: Settings) -> None:
    from research_agent.app import make_plan

    services = _services(tmp_settings)
    lib = tmp_settings.data_dir / "lib"
    lib.mkdir(parents=True)
    (lib / "h.txt").write_text(
        "hopfield-notes\n\nHopfield networks store patterns as attractors of an energy function."
    )
    services.ingestor.ingest_dir(lib)
    chunk = services.store.all_chunks()[0]
    meta = services.store.get_doc(chunk.doc_id)
    assert meta is not None
    ev = EvidenceStore().add_chunk(chunk, meta)
    brief = Brief(
        run_id="run-src", question="q", answer_markdown="a", status="supported", citations=[ev]
    )
    tmp_settings.runs_dir.mkdir(parents=True, exist_ok=True)
    (tmp_settings.runs_dir / "run-src.brief.json").write_text(brief.model_dump_json())
    llm = FakeLLM([proposals(1), *novelty_calls(1)])
    plan, path = make_plan(
        tmp_settings,
        GOAL,
        llm=llm,
        services=services,
        source_run_ids=["run-src"],
        run_id="plan-run",
    )
    assert path.is_file() and plan.source_run_ids == ["run-src"] and plan.run_id == "plan-run"
    assert (tmp_settings.runs_dir / "plan-run.json").is_file()


class _GreedyGatherLLM:
    """Planner asks three sub-questions; agents never stop searching on their own."""

    model = "fake"

    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def chat(self, messages: list[Any], tools: Any = None, **_: Any) -> LLMResponse:
        from research_agent.crew import prompts

        self.calls.append(list(messages))
        system = messages[0].content
        if system == prompts.PLANNER_PROMPT:
            subs = [{"id": f"q{i}", "text": GOAL, "route": "library"} for i in range(1, 4)]
            return fake_text(json.dumps({"sub_questions": subs, "needs_comparison": False}))
        if system == prompts.STRATEGIST_PROMPT:
            return proposals(3)
        if system == prompts.NOVELTY_QUERY_PROMPT:
            return queries()
        if system == prompts.NOVELTY_JUDGE_PROMPT:
            return judge()
        return fake_tool("search_library", query="hopfield")


def test_greedy_gather_cannot_starve_propose_and_novelty(
    tool_ctx: ToolContext, tmp_settings: Settings
) -> None:
    llm = _GreedyGatherLLM()
    rec = RunRecorder(GOAL, {})
    crew = PlanCrew(llm, default_registry(), tool_ctx, tmp_settings)  # type: ignore[arg-type]
    plan = crew.run(GOAL, rec, [])
    assert len(plan.directions) == 3
    assert all(d.novelty is not None for d in plan.directions)
    assert len(llm.calls) <= tmp_settings.plan_max_llm_calls
