import re
from typing import Literal

from research_agent.arxiv_client import ArxivPaper
from research_agent.retrieval.sparse import SparseIndex
from research_agent.types import Chunk, DocMeta, Evidence

PROMPT_EVIDENCE_CHARS = 24000


class EvidenceStore:
    def __init__(self) -> None:
        self._items: dict[str, Evidence] = {}
        self._by_chunk: dict[str, str] = {}

    def _insert(
        self,
        chunk_id: str,
        doc_id: str,
        title: str,
        page: int | None,
        text: str,
        source: Literal["library", "arxiv"],
    ) -> Evidence:
        if chunk_id in self._by_chunk:
            return self._items[self._by_chunk[chunk_id]]
        eid = f"E{len(self._items) + 1}"
        ev = Evidence(eid, chunk_id, doc_id, title, page, text, source)
        self._items[eid] = ev
        self._by_chunk[chunk_id] = eid
        return ev

    def add_chunk(self, chunk: Chunk, meta: DocMeta) -> Evidence:
        return self._insert(
            chunk.chunk_id, chunk.doc_id, meta.title, chunk.page, chunk.text, "library"
        )

    def add_abstract(self, paper: ArxivPaper) -> Evidence:
        return self._insert(
            f"arxiv:{paper.arxiv_id}:abstract",
            f"arxiv:{paper.arxiv_id}",
            paper.title,
            None,
            paper.summary,
            "arxiv",
        )

    def add_evidence(self, ev: Evidence) -> Evidence:
        """Re-add evidence from another run; it gets a fresh E-id."""
        return self._insert(ev.chunk_id, ev.doc_id, ev.title, ev.page, ev.text, ev.source)

    def get(self, eid: str) -> Evidence | None:
        return self._items.get(eid)

    def all(self) -> list[Evidence]:
        return list(self._items.values())

    def render(
        self,
        eids: list[str] | None = None,
        max_chars: int = 1200,
        total_chars: int | None = None,
        first: list[str] | None = None,
        query: str | None = None,
    ) -> str:
        """Render capped evidence, ranked by query with `first` ids breaking score ties."""
        items = self.all() if eids is None else [e for i in eids if (e := self.get(i))]
        if first:
            rank = {eid: n for n, eid in enumerate(first)}
            items = sorted(items, key=lambda e: rank.get(e.eid, len(rank)))
        if query and items:
            # Rank before truncation so early, unrelated searches cannot hide later discoveries.
            index = SparseIndex()
            index.build([e.eid for e in items], [f"{e.title}\n{e.text}" for e in items])
            scores = dict(index.search(query, len(items)))
            items = sorted(items, key=lambda e: -scores.get(e.eid, 0.0))
        blocks: list[str] = []
        used = 0
        for e in items:
            block = _block(e, max_chars)
            if blocks and total_chars is not None and used + len(block) > total_chars:
                break
            blocks.append(block)
            used += len(block)
        return "\n".join(blocks)


_EID_TAG = re.compile(r"\[(E\d+)\]")


def sanitise(text: str) -> str:
    """Neutralise text that could spoof an evidence tag or an evidence id."""
    return _EID_TAG.sub(r"(\1)", text).replace("<", "&lt;").replace(">", "&gt;")


def _block(e: Evidence, max_chars: int) -> str:
    title = sanitise(e.title).replace('"', "'")
    page = f' page="{e.page}"' if e.page is not None else ""
    head = f'<evidence id="{e.eid}" source="{e.source}" title="{title}"{page}>'
    return f"{head}\n{sanitise(e.text[:max_chars])}\n</evidence>"
