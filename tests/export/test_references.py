from research_agent.export.methods import critique_verdicts, methods_summary
from research_agent.export.references import build_references

from .conftest import DOCS, KIRK, LOCAL, ev, make_brief, make_run


def test_references_numbered_by_first_citation() -> None:
    refs, labels = build_references(make_brief("x [E3] y [E1]"), DOCS)
    assert [r.doc_id for r in refs] == [LOCAL.doc_id, KIRK.doc_id]
    assert [r.n for r in refs] == [1, 2]
    assert labels == {"E3": "[1]", "E1": "[2, p.4]"}


def test_same_paper_many_pages_merged() -> None:
    brief = make_brief(
        "a [E1] b [E2]", citations=[ev("E1", KIRK.doc_id, 4), ev("E2", KIRK.doc_id, 6)]
    )
    refs, labels = build_references(brief, DOCS)
    assert len(refs) == 1
    assert refs[0].pages == [4, 6]
    assert refs[0].eids == ["E1", "E2"]
    assert refs[0].arxiv_id == KIRK.doc_id
    assert labels["E2"] == "[1, p.6]"


def test_methods_counts_from_run() -> None:
    m = methods_summary(make_brief(), make_run())
    assert (m.llm_calls, m.cached_calls, m.tool_calls) == (9, 2, 6)
    assert (m.input_tokens, m.output_tokens, m.latency_s) == (100, 20, 2.5)
    assert (m.claims_total, m.claims_supported) == (2, 1)
    assert m.model == "m1"
    assert m.retrieval == {"rrf_k": 60, "retrieval_k": 8}


def test_malformed_verdicts_are_skipped() -> None:
    run = make_run()
    run.steps[-1].output = {
        "verdicts": [{"claim": "ok", "supported": True, "reason": "r"}, {"x": 1}]
    }
    assert [v.claim for v in critique_verdicts(run)] == ["ok"]
