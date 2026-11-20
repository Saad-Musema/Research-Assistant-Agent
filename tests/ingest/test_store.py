from pathlib import Path

from research_agent.ingest.store import ChunkStore
from research_agent.types import Chunk, DocMeta


def _chunks(n: int = 4) -> list[Chunk]:
    return [Chunk(f"d:{i:04d}", "d", i, f"text {i}", 1, None) for i in range(n)]


def _meta() -> DocMeta:
    return DocMeta("d", "Title", "file", "/x/d.txt", ("A", "B"), 2020)


def test_store_roundtrip_and_neighbors(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "s.db")
    store.add_document(_meta(), _chunks())
    assert store.has_doc("d")
    assert store.get_doc("d") == _meta()
    assert store.get_chunk("d:0001") == _chunks()[1]
    assert [c.seq for c in store.neighbors("d:0002", 1)] == [1, 2, 3]
    assert store.count_chunks() == 4
    assert len(store.all_chunks()) == 4
    assert [d.doc_id for d in store.list_docs()] == ["d"]


def test_store_reingest_replaces(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "s.db")
    store.add_document(_meta(), _chunks())
    store.add_document(_meta(), _chunks())
    assert store.count_chunks() == 4


def test_docmeta_experiment_origin_roundtrips_through_chunk_store(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "c.db")
    meta = DocMeta("exp-1", "Experiment 1", "experiment", None)
    store.add_document(meta, [Chunk("exp-1:0", "exp-1", 0, "text", None, None)])
    assert store.get_doc("exp-1") == meta
