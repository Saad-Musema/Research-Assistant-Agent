import json
import os
from pathlib import Path

import faiss
import numpy as np

_INDEX_FILE = "index.faiss"
_IDS_FILE = "ids.json"


class DenseIndex:
    """Exact inner-product search; vectors are expected L2-normalised (cosine)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._index: faiss.Index = faiss.IndexFlatIP(dim)
        self._ids: list[str] = []

    @property
    def size(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        if not ids:
            return
        arr = np.ascontiguousarray(vecs, dtype=np.float32)
        if arr.shape != (len(ids), self.dim):
            raise ValueError(f"expected shape {(len(ids), self.dim)}, got {arr.shape}")
        self._index.add(arr)
        self._ids.extend(ids)

    def remove(self, drop: set[str]) -> None:
        keep = [i for i, cid in enumerate(self._ids) if cid not in drop]
        if len(keep) == len(self._ids):
            return
        vecs = self._index.reconstruct_n(0, self.size) if self.size else np.zeros((0, self.dim))
        self._index = faiss.IndexFlatIP(self.dim)
        self._index.add(np.ascontiguousarray(vecs[keep], dtype=np.float32))
        self._ids = [self._ids[i] for i in keep]

    def search(self, vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        q = np.ascontiguousarray(vec, dtype=np.float32).reshape(1, self.dim)
        scores, idx = self._index.search(q, min(k, self.size))
        return [(self._ids[j], float(s)) for s, j in zip(scores[0], idx[0], strict=True) if j >= 0]

    def save(self, dir: Path) -> None:
        dir.mkdir(parents=True, exist_ok=True)
        # write-then-replace so a crash never leaves a truncated file
        index_tmp = dir / f"{_INDEX_FILE}.tmp"
        ids_tmp = dir / f"{_IDS_FILE}.tmp"
        faiss.write_index(self._index, str(index_tmp))
        ids_tmp.write_text(json.dumps(self._ids))
        os.replace(index_tmp, dir / _INDEX_FILE)
        os.replace(ids_tmp, dir / _IDS_FILE)

    @classmethod
    def load(cls, dir: Path) -> "DenseIndex":
        index = faiss.read_index(str(dir / _INDEX_FILE))
        obj = cls(index.d)
        obj._index = index
        obj._ids = json.loads((dir / _IDS_FILE).read_text())
        if index.ntotal != len(obj._ids):
            raise ValueError(f"corrupt index: {index.ntotal} vectors but {len(obj._ids)} ids")
        return obj
