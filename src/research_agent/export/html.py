import re
from html import escape

from research_agent.crew.messages import Brief
from research_agent.export.markdown import methods_rows, reference_line
from research_agent.export.methods import critique_verdicts
from research_agent.export.references import apply_labels, build_references
from research_agent.trace.recorder import Run
from research_agent.types import DocMeta

_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_EM = re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])")
_UL = re.compile(r"^\s*[-*] +(.*)$")
_OL = re.compile(r"^\s*\d+[.)] +(.*)$")
_HEAD = re.compile(r"^(#{1,6}) +(.*)$")

_CSS = """
:root{color-scheme:light}
body{font:16px/1.6 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;
color:#1c1c1e;background:#fff}
h1{font-size:1.5rem;line-height:1.3}h2{font-size:1.15rem;margin-top:2rem;
border-bottom:1px solid #ddd;padding-bottom:.25rem}
.status{display:inline-block;padding:.1rem .6rem;border-radius:1rem;font-size:.85rem;
background:#eef;border:1px solid #ccd}
.status.supported{background:#e6f4ea;border-color:#b7dcc0}
.status.partial{background:#fff4d6;border-color:#e8d391}
.status.refused{background:#fde7e7;border-color:#e8b4b4}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.3rem .6rem;
border:1px solid #ddd;vertical-align:top}th{width:10rem;background:#f6f6f6}
code{background:#f3f3f3;padding:0 .25rem;border-radius:3px}
.ok{color:#1a7f37}.bad{color:#b42318}
@media print{body{max-width:none;margin:0}h2{break-after:avoid}li,tr{break-inside:avoid}}
"""


def _inline(s: str) -> str:
    s = _CODE.sub(r"<code>\1</code>", s)
    s = _BOLD.sub(r"<strong>\1</strong>", s)
    return _EM.sub(r"<em>\1</em>", s)


def render_markdown_safe(md: str) -> str:
    """Paragraphs, headings, lists, emphasis and code. Escapes first; no raw HTML survives."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", escape(md.strip(), quote=True)):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if all(_UL.match(ln) for ln in lines):
            items = "".join(
                f"<li>{_inline(m.group(1))}</li>" for ln in lines if (m := _UL.match(ln))
            )
            out.append(f"<ul>{items}</ul>")
        elif all(_OL.match(ln) for ln in lines):
            items = "".join(
                f"<li>{_inline(m.group(1))}</li>" for ln in lines if (m := _OL.match(ln))
            )
            out.append(f"<ol>{items}</ol>")
        elif len(lines) == 1 and (h := _HEAD.match(lines[0])):
            level = min(len(h.group(1)) + 2, 6)
            out.append(f"<h{level}>{_inline(h.group(2))}</h{level}>")
        else:
            out.append(f"<p>{_inline('<br>'.join(lines))}</p>")
    return "\n".join(out)


def to_html(brief: Brief, run: Run, docs: dict[str, DocMeta]) -> str:
    refs, _ = build_references(brief, docs)
    e = escape
    parts = [
        f"<h1>{e(brief.question)}</h1>",
        f'<p><span class="status {e(brief.status)}">{e(brief.status)}</span> {len(refs)} refs</p>',
        render_markdown_safe(apply_labels(brief.answer_markdown, refs, brief.citations)),
    ]
    verdicts = critique_verdicts(run)
    if verdicts:
        items = "".join(
            f'<li><span class="{"ok" if v.supported else "bad"}">'
            f"{'✓' if v.supported else '✗'}</span> {e(v.claim)} — {e(v.reason)}</li>"
            for v in verdicts
        )
        parts.append(f"<h2>Claims check</h2><ul>{items}</ul>")
    if refs:
        items = "".join(f"<li>{e(reference_line(r))}</li>" for r in refs)
        parts.append(f"<h2>References</h2><ol>{items}</ol>")
    if brief.gaps:
        parts.append(
            "<h2>Gaps</h2><ul>" + "".join(f"<li>{e(g)}</li>" for g in brief.gaps) + "</ul>"
        )
    rows = "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in methods_rows(brief, run))
    parts.append(f"<h2>Methods</h2><table>{rows}</table>")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{e(brief.question)}</title><style>{_CSS}</style></head>\n<body>\n"
        + "\n".join(parts)
        + "\n</body></html>\n"
    )
