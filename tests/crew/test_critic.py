from research_agent.crew.base import Budget
from research_agent.crew.critic import Critic, check_citations
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Claim, Draft
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Chunk, DocMeta

QUOTE = "exponential storage capacity"  # 28 chars


def _store() -> EvidenceStore:
    s = EvidenceStore()
    meta = DocMeta("d", "Doc", "file", "/p")
    s.add_chunk(
        Chunk(
            "c1", "d", 0, "Modern  Hopfield networks have Exponential\nStorage Capacity.", 1, None
        ),
        meta,
    )
    return s


def test_check_citations_flags_unknown_eid() -> None:
    d = Draft(answer_markdown="claim [E9]", claims=[])
    assert check_citations(d, _store()) == (["E9"], [])


def test_check_citations_grouped_and_claim_eids() -> None:
    d = Draft(
        answer_markdown="a [E1, E3] b [E1][E2]",
        claims=[Claim(text="x", eids=["E7", "E3"])],
    )
    invalid, _ = check_citations(d, _store())
    assert invalid == ["E3", "E2", "E7"]


def test_check_citations_quote_mismatch() -> None:
    bad = Claim(text='It says "completely fabricated quotation here"', eids=["E1"])
    good = Claim(text=f"It says “{QUOTE.upper()}”", eids=["E1"])
    short = Claim(text='It says "tiny"', eids=["E1"])
    _, mism = check_citations(Draft(answer_markdown="[E1]", claims=[bad]), _store())
    assert len(mism) == 1
    _, mism = check_citations(Draft(answer_markdown="[E1]", claims=[good, short]), _store())
    assert mism == []


def test_critic_forces_unsupported_without_valid_eids() -> None:
    llm = FakeLLM(
        [fake_text('{"verdicts": [{"claim_index": 1, "supported": true, "reason": "r"}]}')]
    )
    d = Draft(
        answer_markdown="[E1] [E9]",
        claims=[Claim(text="ok", eids=["E1"]), Claim(text="ghost claim", eids=["E9"])],
    )
    c = Critic(llm, RunRecorder("q", {}), Budget(5, 5)).critique(d, _store())
    assert [v.supported for v in c.verdicts] == [True, False]
    assert c.invalid_citations == ["E9"]
    sent = llm.calls[0][-1].content
    assert "ghost claim" not in sent and "ok" in sent


def test_critic_missing_verdicts_marked_unsupported() -> None:
    llm = FakeLLM([fake_text('{"verdicts": []}')])
    d = Draft(answer_markdown="[E1]", claims=[Claim(text="ok", eids=["E1"])])
    c = Critic(llm, RunRecorder("q", {}), Budget(5, 5)).critique(d, _store())
    assert not c.verdicts[0].supported
    assert c.verdicts[0].reason == "judge returned no verdict"


def test_critic_zero_claims_skips_llm() -> None:
    llm = FakeLLM([])
    c = Critic(llm, RunRecorder("q", {}), Budget(5, 5)).critique(
        Draft(answer_markdown="", claims=[]), _store()
    )
    assert c.verdicts == [] and llm.calls == []


def test_critic_charges_budget() -> None:
    b = Budget(5, 5)
    llm = FakeLLM([fake_text("bad"), fake_text('{"verdicts": []}')])
    Critic(llm, RunRecorder("q", {}), b).critique(
        Draft(answer_markdown="[E1]", claims=[Claim(text="ok", eids=["E1"])]), _store()
    )
    assert b.llm_calls == 2
