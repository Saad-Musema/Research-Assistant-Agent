import re
from dataclasses import dataclass

from research_agent.crew.messages import Brief
from research_agent.types import DocMeta, Evidence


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


# A citation run: consecutive bracketed E-id lists separated only by whitespace.
_RUN = re.compile(r"(?:\[\s*E[0-9]+(?:\s*[,;]\s*E[0-9]+)*\s*\]\s*)+")
_EID = re.compile(r"E[0-9]+")


def paper_key(doc_id: str) -> str:
    """`arxiv:<id>[:abstract]` and the bare library id name the same paper."""
    if doc_id.startswith("arxiv:"):
        return doc_id.removeprefix("arxiv:").removesuffix(":abstract")
    return doc_id


def build_references(
    brief: Brief, docs: dict[str, DocMeta]
) -> tuple[list[Reference], dict[str, str]]:
    """References numbered by first citation in the answer, plus an eid -> label map."""
    by_eid = {c.eid: c for c in brief.citations}
    numbers: dict[str, int] = {}
    members: dict[str, list[str]] = {}
    for m in _RUN.finditer(brief.answer_markdown):
        eids = _EID.findall(m.group(0))
        if any(e not in by_eid for e in eids):
            continue
        for eid in eids:
            key = paper_key(by_eid[eid].doc_id)
            numbers.setdefault(key, len(numbers) + 1)
            if eid not in members.setdefault(key, []):
                members[key].append(eid)

    refs: list[Reference] = []
    for key, n in numbers.items():
        evs = [by_eid[e] for e in members[key]]
        meta = docs.get(key) or docs.get(evs[0].doc_id)
        is_arxiv = meta.origin == "arxiv" if meta else any(_is_arxiv(e) for e in evs)
        refs.append(
            Reference(
                n=n,
                doc_id=key,
                title=meta.title if meta else evs[0].title,
                authors=meta.authors if meta else (),
                year=meta.year if meta else None,
                arxiv_id=key if is_arxiv else None,
                pages=sorted({e.page for e in evs if e.page is not None}),
                eids=members[key],
            )
        )
    labels = {
        eid: _label({numbers[paper_key(by_eid[eid].doc_id)]: _pages([by_eid[eid]])})
        for ref in refs
        for eid in ref.eids
    }
    return refs, labels


def _is_arxiv(ev: Evidence) -> bool:
    return ev.source == "arxiv" or ev.doc_id.startswith("arxiv:")


def _pages(evs: list[Evidence]) -> list[int]:
    return sorted({e.page for e in evs if e.page is not None})


def _label(pages_by_n: dict[int, list[int]]) -> str:
    parts: list[str] = []
    for n in sorted(pages_by_n):
        pages = pages_by_n[n]
        if not pages:
            parts.append(str(n))
        else:
            tag = "p." if len(pages) == 1 else "pp."
            parts.append(f"{n}, {tag}" + ", ".join(str(p) for p in pages))
    return "[" + "; ".join(parts) + "]"


def apply_labels(text: str, refs: list[Reference], citations: list[Evidence]) -> str:
    """Rewrite each citation run as one label; runs with an unknown id stay verbatim."""
    number = {e: r.n for r in refs for e in r.eids}
    by_eid = {c.eid: c for c in citations}

    def run(m: re.Match[str]) -> str:
        raw = m.group(0)
        eids = _EID.findall(raw)
        if any(e not in number or e not in by_eid for e in eids):
            return raw
        pages: dict[int, set[int]] = {}
        for e in eids:
            found = pages.setdefault(number[e], set())
            if (p := by_eid[e].page) is not None:
                found.add(p)
        label = _label({n: sorted(p) for n, p in pages.items()})
        return label + raw[len(raw.rstrip()) :]

    return _RUN.sub(run, text)
