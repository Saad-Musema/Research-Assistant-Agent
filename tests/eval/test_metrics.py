import numpy as np
import pytest

from research_agent.eval.metrics import (
    aggregate,
    citation_precision,
    citation_validity,
    doc_recall,
    percentile,
    refusal_correct,
)


def test_doc_recall_known() -> None:
    assert doc_recall({"a", "b"}, {"a", "c"}) == 0.5


def test_doc_recall_none_when_no_expected() -> None:
    assert doc_recall({"a"}, set()) is None


def test_citation_validity() -> None:
    assert citation_validity(["E1", "E2", "X"], {"E1", "E2"}) == pytest.approx(2 / 3)
    assert citation_validity([], {"E1"}) is None


def test_citation_precision() -> None:
    assert citation_precision({"a", "b"}, {"a"}) == 0.5
    assert citation_precision(set(), {"a"}) is None
    assert citation_precision({"a"}, set()) is None


@pytest.mark.parametrize(
    ("answerable", "status", "valid", "expected"),
    [
        (True, "supported", True, True),
        (True, "partial", True, True),
        (True, "partial", False, False),
        (True, "refused", True, False),
        (False, "refused", False, True),
        (False, "partial", True, False),
        (False, "supported", True, False),
    ],
)
def test_refusal_correct_matrix(answerable: bool, status: str, valid: bool, expected: bool) -> None:
    assert refusal_correct(answerable, status, valid) is expected


@pytest.mark.parametrize("q", [0, 50, 95, 100])
def test_percentile_matches_numpy(q: float) -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert percentile(vals, q) == pytest.approx(float(np.percentile(vals, q)))


def test_percentile_unsorted_and_single() -> None:
    assert percentile([10.0, 1.0, 4.0], 50) == 4.0
    assert percentile([7.0], 95) == 7.0


def test_aggregate_ignores_none_and_uses_sample_std() -> None:
    assert aggregate([1.0, 3.0, None]) == (2.0, pytest.approx(1.41421356), 2)


def test_aggregate_edge_cases() -> None:
    assert aggregate([5.0]) == (5.0, 0.0, 1)
    assert aggregate([None]) == (0.0, 0.0, 0)


def test_percentile_rejects_out_of_range_q() -> None:
    import pytest

    for q in (-1, 101):
        with pytest.raises(ValueError):
            percentile([1.0, 2.0], q)
