import pytest

from research_agent.crew.base import Budget, BudgetExceeded
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.writer import Writer
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Chunk, DocMeta

DRAFT = '{"answer_markdown": "A [E1]", "claims": [{"text": "A", "eids": ["E1"]}]}'


def _store() -> EvidenceStore:
    s = EvidenceStore()
    s.add_chunk(Chunk("c1", "d", 0, "alpha text", 1, None), DocMeta("d", "Doc", "file", "/p"))
    return s


def test_writer_refuses_on_empty_evidence_without_llm_call() -> None:
    llm = FakeLLM([])
    d = Writer(llm, RunRecorder("q", {}), Budget(5, 5)).write("why?", EvidenceStore(), [], [])
    assert d.refused and d.claims == [] and d.gaps == ["why?"]
    assert d.answer_markdown.startswith("No supporting evidence found")
    assert llm.calls == []


def test_writer_prompt_includes_evidence_and_unsupported() -> None:
    llm = FakeLLM([fake_text(DRAFT)])
    w = Writer(llm, RunRecorder("q", {}), Budget(5, 5))
    d = w.write("q?", _store(), [], ["bad claim"])
    assert d.claims[0].eids == ["E1"]
    user = llm.calls[0][-1].content
    assert "alpha text" in user and "bad claim" in user


def test_writer_charges_repair_to_budget() -> None:
    budget = Budget(5, 5)
    llm = FakeLLM([fake_text("nope"), fake_text(DRAFT)])
    Writer(llm, RunRecorder("q", {}), budget).write("q?", _store(), [], [])
    assert budget.llm_calls == 2


def test_writer_budget_exhausted_raises_unless_overrun() -> None:
    w = Writer(FakeLLM([fake_text(DRAFT)]), RunRecorder("q", {}), Budget(0, 5))
    with pytest.raises(BudgetExceeded):
        w.write("q?", _store(), [], [])
    w = Writer(FakeLLM([fake_text(DRAFT)]), RunRecorder("q", {}), Budget(0, 5))
    assert w.write("q?", _store(), [], [], allow_overrun=True).claims


def test_writer_records_output_on_span() -> None:
    rec = RunRecorder("q", {})
    Writer(FakeLLM([fake_text(DRAFT)]), rec, Budget(5, 5)).write("q?", _store(), [], [])
    step = rec.run().steps[0]
    assert step.kind == "llm" and step.output["text"] == DRAFT
