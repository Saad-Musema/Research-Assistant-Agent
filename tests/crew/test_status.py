from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Claim, ClaimVerdict, Critique, Draft
from research_agent.crew.status import decide_status
from research_agent.types import Chunk, DocMeta


def _store() -> EvidenceStore:
    s = EvidenceStore()
    meta = DocMeta("d", "Doc", "file", "/p")
    s.add_chunk(Chunk("c1", "d", 0, "alpha text", 1, None), meta)
    return s


def _draft(eids: list[str], refused: bool = False, n: int = 1) -> Draft:
    return Draft(
        answer_markdown="x " + " ".join(f"[{e}]" for e in eids),
        claims=[Claim(text=f"c{i}", eids=eids) for i in range(n)],
        refused=refused,
    )


def _crit(*flags: bool, invalid: list[str] | None = None) -> Critique:
    return Critique(
        verdicts=[
            ClaimVerdict(claim=f"c{i}", supported=f, reason="r") for i, f in enumerate(flags)
        ],
        invalid_citations=invalid or [],
    )


def test_status_supported() -> None:
    assert decide_status(_draft(["E1"]), _crit(True), _store()) == "supported"


def test_status_partial_when_one_claim_unsupported() -> None:
    assert decide_status(_draft(["E1"], n=2), _crit(True, False), _store()) == "partial"


def test_status_refused_when_zero_valid_citations() -> None:
    assert decide_status(_draft(["E9"]), _crit(False, invalid=["E9"]), _store()) == "refused"
    assert decide_status(_draft([], n=0), _crit(), _store()) == "refused"


def test_status_refused_when_draft_refused() -> None:
    assert decide_status(_draft(["E1"], refused=True), _crit(True), _store()) == "refused"


def test_status_never_supported_with_invalid_citation() -> None:
    assert decide_status(_draft(["E1", "E9"]), _crit(True, invalid=["E9"]), _store()) == "partial"
