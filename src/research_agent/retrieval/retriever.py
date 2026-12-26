import threading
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
        self._lock = threading.RLock()
        self._texts: dict[str, str] = {}
        if dense is not None:
            self._reconcile()

    @classmethod
    def open(
        cls, store: ChunkStore, embedder: Embedder, index_dir: Path, rrf_k: int = 60
    ) -> "HybridRetriever":
        if (index_dir / "ids.json").exists():
            dense = DenseIndex.load(index_dir)
            if dense.dim != embedder.dim:
                raise ValueError(
                    f"index dimension {dense.dim} does not match embedder dimension "
                    f"{embedder.dim}; re-ingest the library"
                )
            return cls(store, embedder, index_dir, rrf_k, dense=dense)
        return cls(store, embedder, index_dir, rrf_k)

    def _reconcile(self) -> None:
        """Make the dense index match the store: drop unknown ids, embed missing chunks."""
        chunks = self.store.all_chunks()
        in_store = {c.chunk_id for c in chunks}
        stale = {i for i in self.dense.ids if i not in in_store}
        if stale:
            self.dense.remove(stale)
        kept = set(self.dense.ids)
        self._texts = {c.chunk_id: c.text for c in chunks if c.chunk_id in kept}
        missing = [c for c in chunks if c.chunk_id not in self._texts]
        if missing:
            self.index_chunks(missing)
        else:
            self._rebuild_sparse()

    def _rebuild_sparse(self) -> None:
        ids = list(self._texts)
        self.sparse.build(ids, [self._texts[i] for i in ids])

    def index_chunks(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self._index_chunks(chunks)

    def _index_chunks(self, chunks: list[Chunk]) -> None:
        known = set(self.dense.ids)
        new = list({c.chunk_id: c for c in chunks if c.chunk_id not in known}.values())
        if not new:
            return
        self.dense.add([c.chunk_id for c in new], self.embedder.embed([c.text for c in new]))
        self._texts.update({c.chunk_id: c.text for c in new})
        self._rebuild_sparse()

    def remove_doc(self, doc_id: str) -> None:
        with self._lock:
            self._remove_doc(doc_id)

    def _remove_doc(self, doc_id: str) -> None:
        drop = {i for i in self.dense.ids if _doc_of(i) == doc_id}
        if not drop:
            return
        self.dense.remove(drop)
        for i in drop:
            self._texts.pop(i, None)
        self._rebuild_sparse()

    def search(
        self,
        query: str,
        k: int = 8,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        max_per_doc: int | None = None,
    ) -> list[Hit]:
        with self._lock:
            if max_per_doc is None:
                return self._search(query, k, mode)
            # Over-fetch, then keep at most max_per_doc chunks per document so one long
            # paper cannot crowd out the others.
            out: list[Hit] = []
            per_doc: dict[str, int] = {}
            for hit in self._search(query, max(k * 6, 40), mode):
                doc_id = _doc_of(hit.chunk_id)
                if per_doc.get(doc_id, 0) >= max_per_doc:
                    continue
                per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
                out.append(hit)
                if len(out) == k:
                    break
            return out

    def _search(self, query: str, k: int, mode: str) -> list[Hit]:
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
        with self._lock:
            self.dense.save(self.index_dir)
