from typing import Literal

from research_agent.arxiv_client import ArxivPaper
from research_agent.types import Chunk, DocMeta, Evidence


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

    def get(self, eid: str) -> Evidence | None:
        return self._items.get(eid)

    def all(self) -> list[Evidence]:
        return list(self._items.values())

    def render(self, eids: list[str] | None = None, max_chars: int = 1200) -> str:
        items = self.all() if eids is None else [e for i in eids if (e := self.get(i))]
        blocks = []
        for e in items:
            page = f" (p. {e.page})" if e.page is not None else ""
            blocks.append(f"[{e.eid}] {e.title}{page}\n{e.text[:max_chars]}")
        return "\n\n".join(blocks)
