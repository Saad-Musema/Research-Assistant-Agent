from research_agent.crew.plan_messages import Direction, Novelty, PriorWork, ResearchPlan
from research_agent.export.plan import plan_to_html, plan_to_markdown

from .conftest import DOCS, KIRK, LOCAL, ev


def _direction(did: str, title: str, eids: list[str], novelty: Novelty | None) -> Direction:
    return Direction(
        id=did,
        title=title,
        summary=f"summary {did} [{eids[0]}]",
        hypothesis="h",
        falsifying_experiment="f",
        smallest_experiment="m",
        baselines=["b"],
        metrics=["acc"],
        ablations=[],
        confounds=["c"],
        eids=eids,
        novelty=novelty,
    )


def _plan(**over: object) -> ResearchPlan:
    d1 = _direction(
        "d1",
        "Sparse replay",
        ["E3"],
        Novelty(verdict="novel", reason="nothing close", eids=[], scope="library+arxiv"),
    )
    d2 = _direction(
        "d2",
        "Elastic consolidation",
        ["E1", "E3"],
        Novelty(verdict="done_before", reason="same method", eids=["E1"], scope="library"),
    )
    d2.prior_work = [
        PriorWork(doc_id=KIRK.doc_id, title=KIRK.title, eids=["E1"], how_it_differs="x")
    ]
    d3 = _direction(
        "d3",
        "Gating",
        ["E3"],
        Novelty(verdict="incremental", reason="close", eids=["E4"], scope="library"),
    )
    d3.prior_work = [
        PriorWork(doc_id=LOCAL.doc_id, title=LOCAL.title, eids=["E4"], how_it_differs="y")
    ]
    base: dict[str, object] = {
        "plan_id": "plan-1",
        "goal": "Improve continual learning",
        "source_run_ids": [],
        "directions": [d1, d2, d3],
        "run_id": "r1",
        "created_at": "2026-11-19T10:00:00",
        "updated_at": "2026-11-19T10:00:00",
        "evidence": [
            ev("E1", KIRK.doc_id, 4),
            ev("E3", LOCAL.doc_id, None),
            ev("E4", LOCAL.doc_id, 2),
        ],
    }
    return ResearchPlan(**{**base, **over})  # type: ignore[arg-type]


def test_plan_markdown_novel_wording_includes_scope() -> None:
    md = plan_to_markdown(_plan(), DOCS)
    assert "No closer prior work found in library+arxiv" in md
    assert "Done before: Overcoming catastrophic forgetting in neural networks [2" in md
    assert "Incremental over: My notes [1" in md
    assert "Novelty: novel" not in md and "**Novelty:** Novel" not in md


def test_plan_references_numbered_across_directions() -> None:
    md = plan_to_markdown(_plan(), DOCS)
    refs = md.split("## References")[1]
    assert "1. My notes" in refs and "2. Overcoming" in refs
    assert "[E" not in md


def test_plan_html_escapes_and_has_no_script() -> None:
    plan = _plan(goal="<script>alert(1)</script> goal")
    plan.directions[0].hypothesis = "<img src=x onerror=alert(1)> **bold**"
    plan.directions[0].title = "<script>x</script>"
    html = plan_to_html(plan, DOCS)
    assert "<script" not in html.lower()
    assert "<img" not in html
    assert "&lt;script&gt;" in html
    assert "<strong>bold</strong>" in html
    assert "No closer prior work found in library+arxiv" in html


def test_plan_markdown_collapses_newlines_in_single_line_fields() -> None:
    plan = _plan(goal="line one\n\n## injected")
    plan.directions[0].note = "a\nb"
    md = plan_to_markdown(plan, DOCS)
    assert md.startswith("# Research plan: line one ## injected\n")
    assert "**Note:** a b" in md


def test_plan_export_handles_degraded_and_empty() -> None:
    plan = _plan(directions=[], evidence=[], degraded_reason="no valid directions")
    assert "no valid directions" in plan_to_markdown(plan, {})
    assert "<html" in plan_to_html(plan, {})


def test_unverified_novelty_is_not_presented_as_prior_work() -> None:
    plan = _plan()
    plan.directions[2].novelty = Novelty(
        verdict="incremental",
        reason="not verified: library search failed",
        eids=[],
        scope="library",
        verified=False,
    )
    plan.directions[2].prior_work = []
    for out in (plan_to_markdown(plan, DOCS), plan_to_html(plan, DOCS)):
        assert "Not verified: library search failed" in out
        assert "an earlier work" not in out
        assert "Incremental over: an" not in out
