from pathlib import Path

from research_agent.ingest.store import ChunkStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.retrieval.retriever import HybridRetriever
from research_agent.types import Chunk, DocMeta


def _setup(tmp_path: Path) -> tuple[ChunkStore, HybridRetriever, list[Chunk]]:
    chunks = [
        Chunk(f"d:{i:04d}", "d", i, f"generic filler passage number {i} about networks", 1, None)
        for i in range(20)
    ]
    chunks[7] = Chunk("d:0007", "d", 7, "Hopfield associative memory retrieval", 1, None)
    store = ChunkStore(tmp_path / "s.db")
    store.add_document(DocMeta("d", "T", "file", None), chunks)
    r = HybridRetriever(store, HashEmbedder(), tmp_path / "idx")
    r.index_chunks(chunks)
    return store, r, chunks


def test_hybrid_finds_exact_term(tmp_path: Path) -> None:
    _, r, _ = _setup(tmp_path)
    hits = r.search("Hopfield")
    assert hits[0].chunk_id == "d:0007"
    assert "sparse" in hits[0].ranks


def test_retriever_persists(tmp_path: Path) -> None:
    store, r, _ = _setup(tmp_path)
    before = r.search("Hopfield memory")[0].chunk_id
    r.save()
    r2 = HybridRetriever.open(store, HashEmbedder(), tmp_path / "idx")
    assert r2.search("Hopfield memory")[0].chunk_id == before


def test_index_chunks_idempotent(tmp_path: Path) -> None:
    _, r, chunks = _setup(tmp_path)
    n = r.dense.size
    r.index_chunks(chunks)
    assert r.dense.size == n == 20


def test_modes_and_remove(tmp_path: Path) -> None:
    _, r, _ = _setup(tmp_path)
    assert set(r.search("Hopfield", mode="sparse")[0].ranks) == {"sparse"}
    assert set(r.search("Hopfield", mode="dense")[0].ranks) == {"dense"}
    r.remove_doc("d")
    assert r.dense.size == 0
    assert r.search("Hopfield") == []
