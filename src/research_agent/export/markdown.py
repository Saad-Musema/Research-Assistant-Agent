from dataclasses import asdict
from typing import Any

from research_agent.crew.messages import Brief
from research_agent.export.methods import critique_verdicts, methods_summary
from research_agent.export.references import Reference, apply_labels, build_references
from research_agent.trace.recorder import Run
from research_agent.types import DocMeta


def _line(s: str) -> str:
    return " ".join(s.split())


def reference_line(ref: Reference) -> str:
    parts = [ref.title]
    if ref.authors:
        names = ref.authors[:3]
        parts.append(", ".join(names) + (" et al." if len(ref.authors) > 3 else ""))
    if ref.year is not None:
        parts.append(str(ref.year))
    if ref.arxiv_id:
        parts.append(f"arXiv:{ref.arxiv_id}")
    if ref.pages:
        parts.append(("p. " if len(ref.pages) == 1 else "pp. ") + ", ".join(map(str, ref.pages)))
    return ". ".join(parts).replace("et al.. ", "et al. ")


def methods_rows(brief: Brief, run: Run) -> list[tuple[str, str]]:
    m = methods_summary(brief, run)
    retrieval = ", ".join(f"{k}={v}" for k, v in m.retrieval.items()) or "n/a"
    return [
        ("Model", f"{m.model} ({m.provider})"),
        ("Retrieval", retrieval),
        ("LLM calls", f"{m.llm_calls} ({m.cached_calls} cached)"),
        ("Tool calls", str(m.tool_calls)),
        ("Tokens in/out", f"{m.input_tokens} / {m.output_tokens}"),
        ("Latency", f"{m.latency_s} s"),
        ("Claims supported", f"{m.claims_supported} / {m.claims_total}"),
        ("Run", f"{run.run_id}, {m.created_at}"),
    ]


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def to_markdown(brief: Brief, run: Run, docs: dict[str, DocMeta]) -> str:
    refs, _ = build_references(brief, docs)
    out = [
        f"# {_line(brief.question)}",
        "",
        f"**Status:** {brief.status} · {len(refs)} references",
        "",
    ]
    out += [apply_labels(brief.answer_markdown, refs, brief.citations).strip(), ""]
    verdicts = critique_verdicts(run)
    if verdicts:
        out += ["## Claims check", ""]
        out += [
            f"- {'✓' if v.supported else '✗'} {_line(v.claim)} — {_line(v.reason)}"
            for v in verdicts
        ]
        out.append("")
    if refs:
        out += ["## References", ""]
        out += [f"{r.n}. {reference_line(r)}" for r in refs]
        out.append("")
    if brief.gaps:
        out += ["## Gaps", ""] + [f"- {_line(g)}" for g in brief.gaps] + [""]
    out += ["## Methods", "", "| | |", "|---|---|"]
    out += [f"| {k} | {_cell(v)} |" for k, v in methods_rows(brief, run)]
    return "\n".join(out) + "\n"


def to_json(brief: Brief, run: Run, docs: dict[str, DocMeta]) -> dict[str, Any]:
    refs, _ = build_references(brief, docs)
    return {
        "brief": brief.model_dump(mode="json"),
        "references": [asdict(r) for r in refs],
        "methods": asdict(methods_summary(brief, run)),
        "claims": [v.model_dump(mode="json") for v in critique_verdicts(run)],
    }
