import pytest

from research_agent.retrieval.fusion import rrf


def test_rrf_known_answer() -> None:
    out = rrf({"a": ["x", "y", "z"], "b": ["y", "x"]}, k=60)
    assert [i for i, _ in out] == ["x", "y", "z"]
    assert out[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert out[1][1] == pytest.approx(1 / 61 + 1 / 62)
    assert out[2][1] == pytest.approx(1 / 63)


def test_rrf_single_list_preserves_order() -> None:
    out = rrf({"a": ["q", "b", "m"]})
    assert [i for i, _ in out] == ["q", "b", "m"]
