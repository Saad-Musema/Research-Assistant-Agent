import json

from research_agent.crew.base import Budget
from research_agent.crew.critic import Critic
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Claim, Draft
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Chunk, DocMeta


def _store() -> EvidenceStore:
    s = EvidenceStore()
    s.add_chunk(Chunk("c1", "d", 0, "alpha", 1, None), DocMeta("d", "Doc", "file", "/p"))
    return s


def _draft() -> Draft:
    claims = [Claim(text=f"claim {n}", eids=["E1"]) for n in (1, 2, 3)]
    return Draft(answer_markdown="[E1]", claims=claims)


def _critique(verdicts: list[dict[str, object]]):  # type: ignore[no-untyped-def]
    llm = FakeLLM([fake_text(json.dumps({"verdicts": verdicts}))])
    return Critic(llm, RunRecorder("q", {}), Budget(5, 5)).critique(_draft(), _store())


def v(index: int, supported: bool) -> dict[str, object]:
    return {"claim_index": index, "supported": supported, "reason": "r"}


def test_reordered_verdicts_map_by_claim_index() -> None:
    c = _critique([v(3, False), v(1, True), v(2, True)])
    assert [x.supported for x in c.verdicts] == [True, True, False]
    assert [x.claim for x in c.verdicts] == ["claim 1", "claim 2", "claim 3"]


def test_dropped_verdict_is_unsupported_not_shifted() -> None:
    c = _critique([v(1, True), v(3, True)])
    assert [x.supported for x in c.verdicts] == [True, False, True]
    assert c.verdicts[1].reason == "judge returned no verdict"


def test_duplicate_and_out_of_range_verdicts_are_unsupported() -> None:
    c = _critique([v(1, True), v(1, True), v(2, True), v(9, True)])
    assert [x.supported for x in c.verdicts] == [False, True, False]
