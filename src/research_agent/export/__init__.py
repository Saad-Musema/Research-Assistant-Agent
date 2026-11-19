import json
from typing import Literal

from research_agent.crew.messages import Brief
from research_agent.export.bibtex import to_bibtex
from research_agent.export.html import to_html
from research_agent.export.markdown import to_json, to_markdown
from research_agent.export.methods import MethodsSummary, methods_summary
from research_agent.export.references import Reference, build_references
from research_agent.trace.recorder import Run
from research_agent.types import DocMeta

ExportFormat = Literal["md", "bib", "json", "html"]
MEDIA_TYPES: dict[str, str] = {
    "md": "text/markdown",
    "bib": "application/x-bibtex",
    "json": "application/json",
    "html": "text/html",
}


def render_export(fmt: str, brief: Brief, run: Run, docs: dict[str, DocMeta]) -> str:
    if fmt == "md":
        return to_markdown(brief, run, docs)
    if fmt == "bib":
        return to_bibtex(brief, docs)
    if fmt == "json":
        return json.dumps(to_json(brief, run, docs), indent=2, ensure_ascii=False) + "\n"
    return to_html(brief, run, docs)


__all__ = [
    "MEDIA_TYPES",
    "ExportFormat",
    "MethodsSummary",
    "Reference",
    "build_references",
    "methods_summary",
    "render_export",
    "to_bibtex",
    "to_html",
    "to_json",
    "to_markdown",
]
