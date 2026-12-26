from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    seq: int
    text: str
    page: int | None
    section: str | None


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    title: str
    origin: Literal["file", "arxiv", "experiment"]
    path: str | None
    authors: tuple[str, ...] = ()
    year: int | None = None


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    # 1-based rank per retriever: "dense" / "sparse"
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Evidence:
    eid: str
    chunk_id: str
    doc_id: str
    title: str
    page: int | None
    text: str
    source: Literal["library", "arxiv"]


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
