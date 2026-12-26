from research_agent.export.markdown import reference_line, to_json, to_markdown
from research_agent.export.references import Reference

from .conftest import DOCS, make_brief, make_run


def test_markdown_replaces_eids_with_labels() -> None:
    md = to_markdown(make_brief("x [E3] y [E1, E3]"), make_run(), DOCS)
    assert "x [1] y [1; 2, p.4]" in md
    assert "[E" not in md
    assert md.startswith("# Q?")
    for heading in ("## Claims check", "## References", "## Methods"):
        assert heading in md
    assert "✓ c1" in md and "✗ c2" in md
    assert "arXiv:1612.00796" in md and "p. 4" in md


def test_markdown_refused_brief_renders() -> None:
    brief = make_brief("No evidence.", status="refused", citations=[], gaps=["nothing found"])
    md = to_markdown(brief, make_run(), DOCS)
    assert "# Q?" in md and "refused" in md
    assert "## Gaps" in md and "nothing found" in md
    assert "## References" not in md


def test_json_shape() -> None:
    out = to_json(make_brief(), make_run(), DOCS)
    assert set(out) == {"brief", "references", "methods", "claims"}
    assert out["references"][0]["n"] == 1
    assert len(out["claims"]) == 2


def test_markdown_single_line_fields_collapse_newlines() -> None:
    brief = make_brief(gaps=["a\nb"]).model_copy(update={"question": "Q\n# x"})
    md = to_markdown(brief, make_run(), DOCS)
    assert md.startswith("# Q # x\n")
    assert "- a b" in md


def test_reference_line_et_al_and_single_page() -> None:
    ref = Reference(1, "d", "T", ("A", "B", "C", "D"), 2020, None, [3], ["E1"])
    assert reference_line(ref) == "T. A, B, C et al. 2020. p. 3"
