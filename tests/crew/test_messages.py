from research_agent.crew.messages import Claim, ComparisonRow


def test_claim_eids_are_normalised() -> None:
    c = Claim(text="t", eids=["[E1]", "e1", "E2 ", "3", "none", "E10, E11"])
    assert c.eids == ["E1", "E2", "E10", "E11"]


def test_comparison_row_eids_are_normalised() -> None:
    r = ComparisonRow(paper="p", method="m", data="d", result="r", eids=["(e4)"])
    assert r.eids == ["E4"]
