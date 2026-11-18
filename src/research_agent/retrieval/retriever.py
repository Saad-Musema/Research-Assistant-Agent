from pathlib import Path
from typing import Literal

from research_agent.ingest.store import ChunkStore
from research_agent.retrieval.dense import DenseIndex
from research_agent.retrieval.embedders import Embedder
from research_agent.retrieval.fusion import rrf
from research_agent.retrieval.sparse import SparseIndex
from research_agent.types import Chunk, Hit


def _doc_of(chunk_id: str) -> str:
    return chunk_id.rsplit(":", 1)[0]


class HybridRetriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        index_dir: Path,
        rrf_k: int = 60,
        dense: DenseIndex | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.index_dir = index_dir
        self.rrf_k = rrf_k
        self.dense = dense if dense is not None else DenseIndex(embedder.dim)
        self.sparse = SparseIndex()
        self._texts: dict[str, str] = {}
        if dense is not None:
            wanted = set(dense.ids)
            self._texts = {c.chunk_id: c.text for c in store.all_chunks() if c.chunk_id in wanted}
            self._rebuild_sparse()

    @classmethod
    def open(
        cls, store: ChunkStore, embedder: Embedder, index_dir: Path, rrf_k: int = 60
    ) -> "HybridRetriever":
        if (index_dir / "ids.json").exists():
            return cls(store, embedder, index_dir, rrf_k, dense=DenseIndex.load(index_dir))
        return cls(store, embedder, index_dir, rrf_k)

    def _rebuild_sparse(self) -> None:
        ids = list(self._texts)
        self.sparse.build(ids, [self._texts[i] for i in ids])

    def index_chunks(self, chunks: list[Chunk]) -> None:
        known = set(self.dense.ids)
        new = [c for c in chunks if c.chunk_id not in known]
        if not new:
            return
        self.dense.add([c.chunk_id for c in new], self.embedder.embed([c.text for c in new]))
        self._texts.update({c.chunk_id: c.text for c in new})
        self._rebuild_sparse()

    def remove_doc(self, doc_id: str) -> None:
        drop = {i for i in self.dense.ids if _doc_of(i) == doc_id}
        if not drop:
            return
        self.dense.remove(drop)
        for i in drop:
            self._texts.pop(i, None)
        self._rebuild_sparse()

    def search(
        self, query: str, k: int = 8, mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    ) -> list[Hit]:
        n = max(3 * k, 20)
        dense_hits = (
            self.dense.search(self.embedder.embed([query])[0], n) if mode != "sparse" else []
        )
        sparse_hits = self.sparse.search(query, n) if mode != "dense" else []
        ranks = {
            "dense": {cid: r for r, (cid, _) in enumerate(dense_hits, start=1)},
            "sparse": {cid: r for r, (cid, _) in enumerate(sparse_hits, start=1)},
        }
        if mode == "hybrid":
            fused = rrf(
                {
                    "dense": [cid for cid, _ in dense_hits],
                    "sparse": [cid for cid, _ in sparse_hits],
                },
                self.rrf_k,
            )
        else:
            fused = dense_hits if mode == "dense" else sparse_hits
        return [
            Hit(cid, score, {name: r[cid] for name, r in ranks.items() if cid in r})
            for cid, score in fused[:k]
        ]

    def save(self) -> None:
        self.dense.save(self.index_dir)
