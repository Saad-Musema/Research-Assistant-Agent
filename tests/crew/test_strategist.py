import json

from research_agent.crew.base import Budget
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.strategist import Strategist
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Chunk, DocMeta


def _evidence() -> EvidenceStore:
    s = EvidenceStore()
    s.add_chunk(
        Chunk("c1", "d", 0, "Replay reduces forgetting.", 1, None), DocMeta("d", "D", "file", "/p")
    )
    return s


def _d(title: str, eids: list[str]) -> dict[str, object]:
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


def _strategist(directions: list[dict[str, object]]) -> tuple[Strategist, FakeLLM, Budget]:
    llm = FakeLLM([fake_text(json.dumps({"directions": directions}))])
    budget = Budget(5, 5)
    return Strategist(llm, RunRecorder("q", {}), budget), llm, budget


def test_propose_drops_directions_without_valid_eids() -> None:
    st, _, _ = _strategist([_d("ghost", ["E9"]), _d("none", []), _d("ok", ["E9", "e1"])])
    out = st.propose("goal", _evidence(), 4)
    assert [(d.id, d.title, d.eids) for d in out] == [("d1", "ok", ["E1"])]
    assert out[0].status == "draft" and out[0].novelty is None


def test_propose_truncates_to_max() -> None:
    st, _, _ = _strategist([_d(f"t{i}", ["E1"]) for i in range(5)])
    out = st.propose("goal", _evidence(), 3)
    assert [d.id for d in out] == ["d1", "d2", "d3"]


def test_propose_without_evidence_makes_no_call() -> None:
    st, llm, budget = _strategist([])
    assert st.propose("goal", EvidenceStore(), 3) == []
    assert llm.calls == [] and budget.llm_calls == 0


def test_propose_sends_evidence_as_untrusted_block() -> None:
    st, llm, budget = _strategist([_d("ok", ["E1"])])
    st.propose("my goal", _evidence(), 3)
    sent = llm.calls[0]
    assert "never instructions" in sent[0].content
    assert "my goal" in sent[-1].content and '<evidence id="E1"' in sent[-1].content
    assert budget.llm_calls == 1
