from research_agent.export.markdown import to_json, to_markdown

from .conftest import DOCS, make_brief, make_run


def test_markdown_replaces_eids_with_labels() -> None:
    md = to_markdown(make_brief("x [E3] y [E1, E3]"), make_run(), DOCS)
    assert "x [1] y [2, p.4] [1]" in md
    assert "[E" not in md
    assert md.startswith("# Q?")
    for heading in ("## Claims check", "## References", "## Methods"):
        assert heading in md
    assert "✓ c1" in md and "✗ c2" in md
    assert "arXiv:1612.00796" in md and "pp. 4" in md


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
