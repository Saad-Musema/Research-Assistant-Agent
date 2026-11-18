from pathlib import Path

import pymupdf

from research_agent.ingest.ingestor import Ingestor
from research_agent.ingest.store import ChunkStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.retrieval.retriever import HybridRetriever


def _ingestor(tmp_path: Path) -> tuple[ChunkStore, HybridRetriever, Ingestor]:
    store = ChunkStore(tmp_path / "s.db")
    r = HybridRetriever(store, HashEmbedder(), tmp_path / "idx")
    return store, r, Ingestor(store, r, target_chars=300, overlap_chars=50)


def _txt(path: Path) -> None:
    path.write_text("Intro Title\n\n" + "Predictive coding minimises prediction error. " * 40)


def test_ingestor_reingest_no_duplicates(tmp_path: Path) -> None:
    store, r, ing = _ingestor(tmp_path)
    p = tmp_path / "My Paper.txt"
    _txt(p)
    meta = ing.ingest_path(p)
    assert meta.doc_id == "my-paper"
    n_chunks, n_vecs = store.count_chunks(), r.dense.size
    assert n_chunks > 1
    ing.ingest_path(p)
    assert store.count_chunks() == n_chunks
    assert r.dense.size == n_vecs == n_chunks


def test_ingest_dir_reports_skipped(tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    _txt(d / "good.txt")
    doc = pymupdf.open()
    doc.new_page()
    doc.save(d / "blank.pdf")
    _, _, ing = _ingestor(tmp_path)
    report = ing.ingest_dir(d)
    assert report.added == ["good"]
    assert len(report.skipped) == 1
    assert report.skipped[0][0] == "blank.pdf"
    assert report.skipped[0][1]
