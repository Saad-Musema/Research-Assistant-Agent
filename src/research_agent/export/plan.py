from dataclasses import dataclass
from html import escape

from research_agent.crew.messages import Brief
from research_agent.crew.plan_messages import Direction, ResearchPlan
from research_agent.export.html import _CSS, render_markdown_safe
from research_agent.export.markdown import reference_line
from research_agent.export.references import Reference, apply_labels, build_references
from research_agent.types import DocMeta, Evidence

_LISTS = (
    ("Baselines", "baselines"),
    ("Metrics", "metrics"),
    ("Ablations", "ablations"),
    ("Confounds", "confounds"),
)
_PLAN_CSS = ".nov{font-weight:600}.meta{color:#666;font-size:.9rem}"


@dataclass
class _Refs:
    refs: list[Reference]
    labels: dict[str, str]
    citations: list[Evidence]

    def text(self, s: str) -> str:
        return apply_labels(s, self.refs, self.citations)

    def eids(self, eids: list[str]) -> str:
        return " ".join(dict.fromkeys(self.labels.get(e, f"[{e}]") for e in eids))

    def number(self, doc_id: str, eids: list[str]) -> str:
        for r in self.refs:
            if r.doc_id == doc_id:
                return f"[{r.n}]"
        return self.eids(eids[:1]) if eids else ""


def _appearance(plan: ResearchPlan) -> list[str]:
    """E-ids in reading order: each direction's evidence, novelty evidence, then prior work."""
    order: list[str] = []
    for d in plan.directions:
        order += d.eids
        if d.novelty:
            order += d.novelty.eids
        for p in d.prior_work:
            order += p.eids
    return list(dict.fromkeys(order))


def _build_refs(plan: ResearchPlan, docs: dict[str, DocMeta]) -> _Refs:
    pseudo = Brief(
        run_id=plan.run_id,
        question=plan.goal,
        # "|" keeps each id its own citation run so one unknown id cannot hide the others.
        answer_markdown=" | ".join(f"[{e}]" for e in _appearance(plan)),
        status="supported",
        citations=plan.evidence,
    )
    refs, labels = build_references(pseudo, docs)
    return _Refs(refs, labels, plan.evidence)


def _novelty_line(d: Direction, refs: _Refs) -> str:
    n = d.novelty
    if n is None:
        return "Novelty not checked"
    if not n.verified:
        return f"Not verified: {n.why_unverified}"
    if n.verdict == "novel":
        return f"No closer prior work found in {n.scope}"
    prior = next((p for p in d.prior_work if set(p.eids) & set(n.eids)), None)
    if prior is None and d.prior_work:
        prior = d.prior_work[0]
    if prior is not None:
        title, ref = prior.title, refs.number(prior.doc_id, prior.eids)
    else:
        title, ref = "an earlier work", refs.eids(n.eids[:1])
    head = "Done before" if n.verdict == "done_before" else "Incremental over"
    return f"{head}: {title} {ref}".rstrip()


def _fields(d: Direction) -> list[tuple[str, str]]:
    return [
        ("Hypothesis", d.hypothesis),
        ("Falsifying experiment", d.falsifying_experiment),
        ("Smallest experiment", d.smallest_experiment),
    ]


def _line(s: str) -> str:
    return " ".join(s.split())


def _heading(plan: ResearchPlan) -> str:
    approved = sum(1 for d in plan.directions if d.status == "approved")
    rejected = sum(1 for d in plan.directions if d.status == "rejected")
    return (
        f"{len(plan.directions)} directions · {approved} approved · {rejected} rejected"
        f" · plan {plan.plan_id}"
    )


def plan_to_markdown(plan: ResearchPlan, docs: dict[str, DocMeta]) -> str:
    refs = _build_refs(plan, docs)
    out = [f"# Research plan: {_line(plan.goal)}", "", f"**{_heading(plan)}**", ""]
    if plan.degraded_reason:
        out += [f"> Degraded: {_line(plan.degraded_reason)}", ""]
    for i, d in enumerate(plan.directions, 1):
        out += [f"## {i}. {_line(d.title)} ({d.status})", "", refs.text(d.summary), ""]
        out += [f"**{label}:** {refs.text(text)}" for label, text in _fields(d)]
        for label, attr in _LISTS:
            items = getattr(d, attr)
            if items:
                out += ["", f"**{label}:**"] + [f"- {refs.text(x)}" for x in items]
        out += ["", f"**Evidence:** {refs.eids(d.eids)}", ""]
        out.append(f"**Novelty:** {_novelty_line(d, refs)}")
        if d.novelty and d.novelty.verified:
            out.append(refs.text(d.novelty.reason))
        for p in d.prior_work:
            out.append(
                f"- {p.title} {refs.number(p.doc_id, p.eids)}: {refs.text(p.how_it_differs)}"
            )
        if d.note:
            out += ["", f"**Note:** {_line(d.note)}"]
        out.append("")
    if refs.refs:
        out += ["## References", ""] + [f"{r.n}. {reference_line(r)}" for r in refs.refs] + [""]
    return "\n".join(out)


def plan_to_html(plan: ResearchPlan, docs: dict[str, DocMeta]) -> str:
    refs = _build_refs(plan, docs)
    e = escape

    def md(s: str) -> str:
        return render_markdown_safe(refs.text(s))

    parts = [f"<h1>Research plan: {e(plan.goal)}</h1>", f'<p class="meta">{e(_heading(plan))}</p>']
    if plan.degraded_reason:
        parts.append(f"<p><strong>Degraded:</strong> {e(plan.degraded_reason)}</p>")
    for i, d in enumerate(plan.directions, 1):
        parts += [
            f'<h2>{i}. {e(d.title)} <span class="status {e(d.status)}">{e(d.status)}</span></h2>',
            md(d.summary),
        ]
        for label, text in _fields(d):
            parts.append(f"<p><strong>{e(label)}:</strong></p>{md(text)}")
        for label, attr in _LISTS:
            items = getattr(d, attr)
            if items:
                lis = "".join(f"<li>{e(refs.text(x))}</li>" for x in items)
                parts.append(f"<p><strong>{e(label)}:</strong></p><ul>{lis}</ul>")
        parts.append(f"<p><strong>Evidence:</strong> {e(refs.eids(d.eids))}</p>")
        parts.append(f'<p class="nov">Novelty: {e(_novelty_line(d, refs))}</p>')
        if d.novelty and d.novelty.verified:
            parts.append(md(d.novelty.reason))
        if d.prior_work:
            lis = "".join(
                f"<li>{e(p.title)} {e(refs.number(p.doc_id, p.eids))}: "
                f"{e(refs.text(p.how_it_differs))}</li>"
                for p in d.prior_work
            )
            parts.append(f"<ul>{lis}</ul>")
        if d.note:
            parts.append(f"<p><strong>Note:</strong> {e(d.note)}</p>")
    if refs.refs:
        lis = "".join(f"<li>{e(reference_line(r))}</li>" for r in refs.refs)
        parts.append(f"<h2>References</h2><ol>{lis}</ol>")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Research plan: {e(plan.goal)}</title><style>{_CSS}{_PLAN_CSS}</style>"
        "</head>\n<body>\n" + "\n".join(parts) + "\n</body></html>\n"
    )
