from research_agent.trace.html import render_run_html
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Usage


def test_html_escapes_content() -> None:
    rec = RunRecorder("<b>q</b>", {})
    rec.record("tool", "scout", "in", "<script>x</script>")
    html = render_run_html(rec.run())
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<b>q</b>" not in html


def test_html_structure() -> None:
    rec = RunRecorder("q", {})
    rec.record("llm", "writer", "i", "o", usage=Usage(input_tokens=3, output_tokens=4))
    html = render_run_html(rec.run())
    assert "<details" in html and "writer" in html
    assert "http://" not in html and "https://" not in html
