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


def test_bm25_works_on_tiny_corpora(tmp_path: Path) -> None:
    for n in (1, 2):
        store = ChunkStore(tmp_path / f"s{n}.db")
        chunks = [
            Chunk(
                f"d{n}:{i:04d}",
                f"d{n}",
                i,
                "Hopfield associative memory" if i == 0 else f"other {i}",
                1,
                None,
            )
            for i in range(n)
        ]
        store.add_document(DocMeta(f"d{n}", "T", "file", None), chunks)
        r = HybridRetriever(store, HashEmbedder(), tmp_path / f"idx{n}")
        r.index_chunks(chunks)
        assert [h.chunk_id for h in r.search("hopfield", mode="sparse")] == [f"d{n}:0000"]


def test_concurrent_search_and_reindex(tmp_path: Path) -> None:
    import threading
    import time

    _store, r, chunks = _setup(tmp_path)
    errors: list[BaseException] = []
    stop = threading.Event()

    def searcher() -> None:
        try:
            while not stop.is_set():
                r.search("Hopfield memory networks")
                time.sleep(0.001)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def mutator() -> None:
        try:
            for _ in range(15):
                r.remove_doc("d")
                r.index_chunks(chunks)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            stop.set()

    threads = [threading.Thread(target=searcher) for _ in range(3)] + [
        threading.Thread(target=mutator)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert r.dense.size == 20


def test_open_reconciles_index_with_store(tmp_path: Path) -> None:
    store, r, chunks = _setup(tmp_path)
    r.save()
    # a document committed to the store but never indexed, and a stale indexed doc
    extra = [Chunk("e:0000", "e", 0, "quantum zebra crossing", 1, None)]
    store.add_document(DocMeta("e", "E", "file", None), extra)
    other = [c for c in chunks if c.chunk_id != "d:0007"]
    store.add_document(DocMeta("d", "T", "file", None), other)
    r2 = HybridRetriever.open(store, HashEmbedder(), tmp_path / "idx")
    assert r2.dense.size == 20
    assert "d:0007" not in r2.dense.ids
    assert r2.search("zebra")[0].chunk_id == "e:0000"
    assert all(store.get_chunk(h.chunk_id) for h in r2.search("generic filler", k=20))


def test_open_rejects_dimension_mismatch(tmp_path: Path) -> None:
    import pytest

    store, r, _ = _setup(tmp_path)
    r.save()
    with pytest.raises(ValueError, match="dimension"):
        HybridRetriever.open(store, HashEmbedder(dim=128), tmp_path / "idx")


def test_dense_load_detects_truncated_ids(tmp_path: Path) -> None:
    import json

    import pytest

    from research_agent.retrieval.dense import DenseIndex

    _, r, _ = _setup(tmp_path)
    r.save()
    (tmp_path / "idx" / "ids.json").write_text(json.dumps(r.dense.ids[:-1]))
    with pytest.raises(ValueError, match="corrupt"):
        DenseIndex.load(tmp_path / "idx")


def test_max_per_doc_lets_other_documents_through(tmp_path: Path) -> None:
    store, r, _ = _setup(tmp_path)
    other = [
        Chunk(f"e:{i:04d}", "e", i, f"networks passage {i} from another paper", 1, None)
        for i in range(3)
    ]
    store.add_document(DocMeta("e", "E", "file", None), other)
    r.index_chunks(other)
    uncapped = r.search("networks passage", k=4)
    capped = r.search("networks passage", k=4, max_per_doc=2)
    assert len(capped) == 4
    docs = [h.chunk_id.split(":")[0] for h in capped]
    assert docs.count("d") <= 2 and docs.count("e") <= 2
    assert {h.chunk_id.split(":")[0] for h in capped} == {"d", "e"}
    assert len(uncapped) == 4
