import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from research_agent.ingest.chunking import chunk_document
from research_agent.ingest.loaders import EmptyDocument, UnsupportedFormat, load_document
from research_agent.ingest.store import ChunkStore
from research_agent.retrieval.retriever import HybridRetriever
from research_agent.types import DocMeta


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def slugify(stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-") or "doc"


class Ingestor:
    def __init__(
        self,
        store: ChunkStore,
        retriever: HybridRetriever,
        target_chars: int,
        overlap_chars: int,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.target_chars = target_chars
        self.overlap_chars = overlap_chars

    def _ingest(
        self,
        path: Path,
        doc_id: str | None,
        origin: Literal["file", "arxiv"],
        title: str | None,
        authors: tuple[str, ...],
        year: int | None,
    ) -> DocMeta:
        loaded = load_document(path)
        doc_id = doc_id or slugify(path.stem)
        chunks = chunk_document(doc_id, loaded.pages, self.target_chars, self.overlap_chars)
        meta = DocMeta(doc_id, title or loaded.title, origin, str(path), authors, year)
        self.retriever.remove_doc(doc_id)
        self.store.add_document(meta, chunks)
        self.retriever.index_chunks(chunks)
        return meta

    def ingest_path(
        self,
        path: Path,
        doc_id: str | None = None,
        origin: Literal["file", "arxiv"] = "file",
        title: str | None = None,
        authors: tuple[str, ...] = (),
        year: int | None = None,
    ) -> DocMeta:
        meta = self._ingest(path, doc_id, origin, title, authors, year)
        self.retriever.save()
        return meta

    def ingest_dir(self, path: Path) -> IngestReport:
        report = IngestReport()
        for f in sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".")):
            name = str(f.relative_to(path))
            try:
                meta = self._ingest(f, None, "file", None, (), None)
            except (UnsupportedFormat, EmptyDocument) as e:
                report.skipped.append((name, str(e)))
            else:
                report.added.append(meta.doc_id)
        self.retriever.save()
        return report
