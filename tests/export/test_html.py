from research_agent.export.html import render_markdown_safe, to_html

from .conftest import DOCS, make_brief, make_run


def test_html_has_no_script_and_escapes_model_text() -> None:
    brief = make_brief("<script>alert(1)</script> and <img src=x onerror=y> [E1]")
    out = to_html(brief, make_run(), DOCS)
    assert "<script" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out
    assert "<img" not in out
    assert "http://" not in out and "https://" not in out


def test_html_escapes_title_and_gaps() -> None:
    brief = make_brief(gaps=["<b>x</b>"])
    brief = brief.model_copy(update={"question": "<i>Q</i>?"})
    out = to_html(brief, make_run(), DOCS)
    assert "&lt;i&gt;Q&lt;/i&gt;?" in out and "&lt;b&gt;x&lt;/b&gt;" in out


def test_html_contains_references_and_methods() -> None:
    out = to_html(make_brief(), make_run(), DOCS)
    assert out.startswith("<!doctype html>")
    assert "@media print" in out
    assert "arXiv:1612.00796" in out
    assert "Claims check" in out and "Methods" in out
    assert "<td>m1 (openai_compat)</td>" in out


def test_html_refused_brief_renders() -> None:
    brief = make_brief("None.", status="refused", citations=[], gaps=["g1"])
    out = to_html(brief, make_run(), DOCS)
    assert "refused" in out and "g1" in out and "References" not in out


def test_render_markdown_safe_basics() -> None:
    out = render_markdown_safe("a **b** *c* `<d>`\n\n- x\n- y\n\n1. p\n2. q")
    assert "<strong>b</strong>" in out and "<em>c</em>" in out
    assert "<code>&lt;d&gt;</code>" in out
    assert out.count("<li>") == 4 and "<ul>" in out and "<ol>" in out
