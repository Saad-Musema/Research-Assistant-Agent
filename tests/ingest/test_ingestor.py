from pathlib import Path

import pymupdf
import pytest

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


def test_ingest_dir_corrupt_pdf_does_not_abort_and_index_is_saved(tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    _txt(d / "a-good.txt")
    (d / "b-corrupt.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    _txt(d / "c-good.txt")
    store, _r, ing = _ingestor(tmp_path)
    report = ing.ingest_dir(d)
    assert report.added == ["a-good", "c-good"]
    assert [n for n, _ in report.skipped] == ["b-corrupt.pdf"]
    assert report.skipped[0][1]
    reopened = HybridRetriever.open(store, HashEmbedder(), tmp_path / "idx")
    assert reopened.dense.size == store.count_chunks() > 0


def test_ingest_dir_doc_id_collision_is_skipped(tmp_path: Path) -> None:
    d = tmp_path / "docs"
    (d / "a").mkdir(parents=True)
    (d / "b").mkdir()
    _txt(d / "a" / "x.txt")
    _txt(d / "b" / "x.txt")
    _txt(d / "My Paper.txt")
    _txt(d / "my-paper.md")
    store, _, ing = _ingestor(tmp_path)
    report = ing.ingest_dir(d)
    assert sorted(report.added) == ["my-paper", "x"]
    assert len(report.skipped) == 2
    assert all("already used by" in reason for _, reason in report.skipped)
    first = store.get_doc("x")
    assert first is not None and first.path is not None and "/a/" in first.path


def test_reingest_same_path_replaces(tmp_path: Path) -> None:
    store, _, ing = _ingestor(tmp_path)
    p = tmp_path / "same.txt"
    _txt(p)
    ing.ingest_path(p)
    n = store.count_chunks()
    ing.ingest_path(p)
    assert store.count_chunks() == n


def test_failed_index_rolls_back_store(tmp_path: Path) -> None:
    store, r, ing = _ingestor(tmp_path)
    p = tmp_path / "boom.txt"
    _txt(p)

    def boom(chunks: list) -> None:
        raise RuntimeError("embedder down")

    r.index_chunks = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        ing.ingest_path(p)
    assert not store.has_doc("boom")
    assert store.count_chunks() == 0
