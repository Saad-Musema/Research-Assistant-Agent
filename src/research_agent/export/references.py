import re
from dataclasses import dataclass

from research_agent.crew.messages import Brief
from research_agent.crew.text import cited_eids
from research_agent.types import DocMeta


@dataclass(frozen=True)
class Reference:
    n: int
    doc_id: str
    title: str
    authors: tuple[str, ...]
    year: int | None
    arxiv_id: str | None
    pages: list[int]
    eids: list[str]


_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_EID = re.compile(r"\bE\d+\b")


def build_references(
    brief: Brief, docs: dict[str, DocMeta]
) -> tuple[list[Reference], dict[str, str]]:
    """References numbered by first citation in the answer, plus an eid -> label map."""
    by_eid = {c.eid: c for c in brief.citations}
    order = [e for e in cited_eids(brief.answer_markdown) if e in by_eid]
    # Citations never cited in the answer (e.g. comparison rows) follow in stored order.
    order += [c.eid for c in brief.citations if c.eid not in order]

    numbers: dict[str, int] = {}
    members: dict[str, list[str]] = {}
    for eid in order:
        doc_id = by_eid[eid].doc_id
        if doc_id not in numbers:
            numbers[doc_id] = len(numbers) + 1
        members.setdefault(doc_id, []).append(eid)

    refs: list[Reference] = []
    for doc_id, n in numbers.items():
        eids = members[doc_id]
        first = by_eid[eids[0]]
        meta = docs.get(doc_id)
        is_arxiv = meta.origin == "arxiv" if meta else first.source == "arxiv"
        refs.append(
            Reference(
                n=n,
                doc_id=doc_id,
                title=meta.title if meta else first.title,
                authors=meta.authors if meta else (),
                year=meta.year if meta else None,
                arxiv_id=doc_id if is_arxiv else None,
                pages=sorted({p for e in eids if (p := by_eid[e].page) is not None}),
                eids=eids,
            )
        )
    labels = {
        eid: f"[{numbers[c.doc_id]}]" if c.page is None else f"[{numbers[c.doc_id]}, p.{c.page}]"
        for eid, c in by_eid.items()
    }
    return refs, labels


def apply_labels(text: str, labels: dict[str, str]) -> str:
    """Replace bracketed E-ids with reference labels; unknown ids are left untouched."""

    def group(m: re.Match[str]) -> str:
        found = _EID.findall(m.group(1))
        if not found or any(e not in labels for e in found):
            return m.group(0)
        return " ".join(labels[e] for e in found)

    return _BRACKET.sub(group, text)
