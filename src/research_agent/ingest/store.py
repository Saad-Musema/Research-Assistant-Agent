import json
import sqlite3
import threading
from pathlib import Path
from typing import Literal, cast

from research_agent.types import Chunk, DocMeta

_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
    doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, origin TEXT NOT NULL,
    path TEXT, authors_json TEXT NOT NULL, year INTEGER);
CREATE TABLE IF NOT EXISTS chunks(
    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, seq INTEGER NOT NULL,
    text TEXT NOT NULL, page INTEGER, section TEXT);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_seq ON chunks(doc_id, seq);
"""

_CHUNK_COLS = "chunk_id, doc_id, seq, text, page, section"


def _chunk(row: tuple) -> Chunk:
    return Chunk(*row)


def _doc(row: tuple) -> DocMeta:
    doc_id, title, origin, path, authors_json, year = row
    return DocMeta(
        doc_id,
        title,
        cast(Literal["file", "arxiv", "experiment"], origin),
        path,
        tuple(json.loads(authors_json)),
        year,
    )


class ChunkStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def has_doc(self, doc_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        return row is not None

    def add_document(self, meta: DocMeta, chunks: list[Chunk]) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (meta.doc_id,))
            self._conn.execute(
                "INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?)",
                (
                    meta.doc_id,
                    meta.title,
                    meta.origin,
                    meta.path,
                    json.dumps(list(meta.authors)),
                    meta.year,
                ),
            )
            self._conn.executemany(
                f"INSERT INTO chunks({_CHUNK_COLS}) VALUES (?,?,?,?,?,?)",
                [(c.chunk_id, c.doc_id, c.seq, c.text, c.page, c.section) for c in chunks],
            )

    def remove_document(self, doc_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks WHERE chunk_id=?", (chunk_id,)
            ).fetchone()
        return _chunk(row) if row else None

    def get_doc(self, doc_id: str) -> DocMeta | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        return _doc(row) if row else None

    def neighbors(self, chunk_id: str, n: int = 1) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks WHERE doc_id=("
                "SELECT doc_id FROM chunks WHERE chunk_id=?) AND seq BETWEEN "
                "(SELECT seq FROM chunks WHERE chunk_id=?) - ? AND "
                "(SELECT seq FROM chunks WHERE chunk_id=?) + ? ORDER BY seq",
                (chunk_id, chunk_id, n, chunk_id, n),
            ).fetchall()
        return [_chunk(r) for r in rows]

    def list_docs(self) -> list[DocMeta]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM docs ORDER BY doc_id").fetchall()
        return [_doc(r) for r in rows]

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks ORDER BY doc_id, seq"
            ).fetchall()
        return [_chunk(r) for r in rows]

    def count_chunks(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
