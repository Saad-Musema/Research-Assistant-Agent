from __future__ import annotations

import html
import json
from typing import Any

from research_agent.trace.recorder import Run

_PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#b07aa1", "#e15759", "#76b7b2", "#edc948", "#9c755f"]

_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1f2328;background:#fff}
h1{font-size:18px;margin:0 0 8px}
.totals{color:#57606a;margin-bottom:16px}
.totals span{margin-right:16px}
.step{border-top:1px solid #d0d7de;padding:8px 0}
.row{display:flex;align-items:center;gap:10px}
.idx{width:28px;color:#8c959f;text-align:right}
.chip{color:#fff;border-radius:10px;padding:1px 9px;font-size:12px;min-width:56px;text-align:center}
.kind{width:70px;font-family:monospace;font-size:12px}
.kind.error{color:#cf222e;font-weight:600}
.bar{flex:1;background:#f6f8fa;height:10px;border-radius:5px}
.fill{background:#4e79a7;height:10px;border-radius:5px}
.ms{width:80px;text-align:right;font-variant-numeric:tabular-nums}
details{margin:6px 0 0 38px}
pre{background:#f6f8fa;padding:8px;border-radius:6px;overflow:auto;white-space:pre-wrap;
word-break:break-word;margin:4px 0}
@media (prefers-color-scheme:dark){
body{background:#0d1117;color:#e6edf3}
.step{border-color:#30363d}.bar,pre{background:#161b22}.totals{color:#8b949e}}
"""


def _json(x: Any) -> str:
    return html.escape(json.dumps(x, indent=2, ensure_ascii=False, default=str))


def render_run_html(run: Run) -> str:
    agents = sorted({s.agent for s in run.steps})
    colour = {a: _PALETTE[i % len(_PALETTE)] for i, a in enumerate(agents)}
    max_ms = max((s.latency_ms for s in run.steps), default=0.0) or 1.0
    totals = "".join(
        f"<span>{html.escape(str(k))}: <b>{html.escape(f'{v:g}')}</b></span>"
        for k, v in run.totals.items()
    )
    rows = []
    for s in run.steps:
        width = max(0.0, min(100.0, s.latency_ms / max_ms * 100))
        usage = (
            f"<div>usage: {_json(s.usage.model_dump())}</div>" if s.usage is not None else ""
        )
        rows.append(
            f'<div class="step"><div class="row">'
            f'<span class="idx">{s.idx}</span>'
            f'<span class="chip" style="background:{colour[s.agent]}">{html.escape(s.agent)}</span>'
            f'<span class="kind {html.escape(s.kind)}">{html.escape(s.kind)}</span>'
            f'<div class="bar"><div class="fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="ms">{s.latency_ms:.0f} ms</span></div>'
            f"<details><summary>input / output</summary>{usage}"
            f"<b>input</b><pre>{_json(s.input)}</pre>"
            f"<b>output</b><pre>{_json(s.output)}</pre></details></div>"
        )
    legend = " ".join(
        f'<span class="chip" style="background:{colour[a]}">{html.escape(a)}</span>'
        for a in agents
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Run {html.escape(run.run_id)}</title><style>{_CSS}</style></head><body>"
        f"<h1>{html.escape(run.question)}</h1>"
        f'<div class="totals">{html.escape(run.run_id)} · {html.escape(run.created_at)}<br>'
        f"{totals}</div><div>{legend}</div>{''.join(rows)}</body></html>"
    )
