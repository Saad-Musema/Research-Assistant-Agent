from __future__ import annotations

import math


def doc_recall(retrieved_doc_ids: set[str], expected: set[str]) -> float | None:
    if not expected:
        return None
    return len(retrieved_doc_ids & expected) / len(expected)


def citation_validity(cited_eids: list[str], valid_eids: set[str]) -> float | None:
    if not cited_eids:
        return None
    return sum(1 for e in cited_eids if e in valid_eids) / len(cited_eids)


def citation_precision(cited_doc_ids: set[str], expected: set[str]) -> float | None:
    if not cited_doc_ids or not expected:
        return None
    return len(cited_doc_ids & expected) / len(cited_doc_ids)


def refusal_correct(answerable: bool, status: str, has_valid_library_citation: bool) -> bool:
    if answerable:
        return status in {"supported", "partial"} and has_valid_library_citation
    return status == "refused"


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), q in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty list")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def aggregate(values: list[float | None]) -> tuple[float, float, int]:
    """Mean, sample std (ddof=1; 0.0 when n=1) and n, ignoring None."""
    xs = [v for v in values if v is not None]
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0
    mean = sum(xs) / n
    if n == 1:
        return mean, 0.0, 1
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, math.sqrt(var), n
