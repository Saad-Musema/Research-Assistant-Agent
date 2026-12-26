import json
from pathlib import Path
from typing import Any

import pytest

from research_agent.crew.messages import Brief
from research_agent.export.references import apply_labels, build_references
from research_agent.types import Evidence

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "citation_cases.json").read_text(encoding="utf-8")
)["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_citation_case(case: dict[str, Any]) -> None:
    citations = [Evidence(**e) for e in case["evidence"]]
    brief = Brief(
        run_id="r",
        question="Q?",
        answer_markdown=case["answer"],
        status="supported",
        citations=citations,
        gaps=[],
    )
    refs, _ = build_references(brief, {})
    assert apply_labels(case["answer"], refs, citations) == case["expected_text"]
    assert [{"n": r.n, "doc_id": r.doc_id, "pages": r.pages} for r in refs] == case[
        "expected_references"
    ]
