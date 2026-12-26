import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from research_agent.arxiv_client import ArxivClient
from research_agent.crew.evidence import EvidenceStore, sanitise
from research_agent.ingest.ingestor import Ingestor
from research_agent.ingest.store import ChunkStore
from research_agent.llm.base import INVALID_ARGS_KEY, ToolCall, ToolSpec
from research_agent.retrieval.retriever import HybridRetriever


@dataclass
class ToolContext:
    store: ChunkStore
    retriever: HybridRetriever
    evidence: EvidenceStore
    arxiv: ArxivClient
    ingestor: Ingestor
    papers_dir: Path
    retrieval_k: int
    ingest_budget: int
    arxiv_enabled: bool = True
    retrieval_max_per_doc: int | None = None
    ingested: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    ok: bool
    new_eids: list[str] = field(default_factory=list)


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel, ToolContext], ToolOutcome]

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def specs(self, names: list[str]) -> list[ToolSpec]:
        return [self._tools[n].spec() for n in names]

    def call(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolOutcome(f"ERROR: unknown tool {call.name!r}", False)
        if INVALID_ARGS_KEY in call.arguments:
            return ToolOutcome("ERROR: tool arguments were not valid JSON", False)
        try:
            args = tool.args_model.model_validate(call.arguments)
            return tool.fn(args, ctx)
        except ToolError as e:
            return ToolOutcome(f"ERROR: {e}", False)
        except Exception as e:  # noqa: BLE001 - tool failures go to the LLM, not the loop
            return ToolOutcome(f"ERROR: {type(e).__name__}: {e}", False)


MAX_SEARCH_K = 12
MAX_ARXIV_RESULTS = 8
_ARXIV_ID = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)


class SearchLibraryArgs(BaseModel):
    query: str = Field(description="Natural-language search query")
    k: int | None = Field(
        default=None, ge=1, description=f"Number of results (capped at {MAX_SEARCH_K})"
    )


class ReadChunkArgs(BaseModel):
    eid: str = Field(description="Evidence id such as E3")
    neighbors: int = Field(default=1, ge=0, le=5, description="Adjacent chunks each side")


class SearchArxivArgs(BaseModel):
    query: str
    max_results: int = Field(default=5, ge=1, description=f"Capped at {MAX_ARXIV_RESULTS}")


class IngestArxivArgs(BaseModel):
    arxiv_id: str = Field(description="arXiv id such as 2401.00001")

    @field_validator("arxiv_id")
    @classmethod
    def _canonical(cls, v: str) -> str:
        m = _ARXIV_ID.match(v.strip())
        if m is None:
            raise ValueError("expected a new-style arXiv id such as 2401.00001")
        return m.group(1)


def _search_library(args: BaseModel, ctx: ToolContext) -> ToolOutcome:
    assert isinstance(args, SearchLibraryArgs)
    hits = ctx.retriever.search(
        args.query,
        k=min(args.k or ctx.retrieval_k, MAX_SEARCH_K),
        max_per_doc=ctx.retrieval_max_per_doc,
    )
    eids: list[str] = []
    for hit in hits:
        chunk = ctx.store.get_chunk(hit.chunk_id)
        meta = ctx.store.get_doc(chunk.doc_id) if chunk else None
        if chunk and meta:
            eids.append(ctx.evidence.add_chunk(chunk, meta).eid)
    if not eids:
        return ToolOutcome(f"No results in library for: {args.query}", True)
    return ToolOutcome(ctx.evidence.render(eids), True, eids)


def _read_chunk(args: BaseModel, ctx: ToolContext) -> ToolOutcome:
    assert isinstance(args, ReadChunkArgs)
    ev = ctx.evidence.get(args.eid)
    if ev is None:
        raise ToolError(f"unknown evidence id {args.eid}")
    if ev.source == "arxiv":
        raise ToolError(f"{args.eid} is an arxiv abstract; ingest_arxiv it to read its full text")
    meta = ctx.store.get_doc(ev.doc_id)
    if meta is None:
        raise ToolError(f"document {ev.doc_id} not in library")
    eids = [
        ctx.evidence.add_chunk(c, meta).eid
        for c in ctx.store.neighbors(ev.chunk_id, args.neighbors)
    ]
    return ToolOutcome(ctx.evidence.render(eids), True, eids)


def _search_arxiv(args: BaseModel, ctx: ToolContext) -> ToolOutcome:
    assert isinstance(args, SearchArxivArgs)
    if not ctx.arxiv_enabled:
        raise ToolError("arxiv disabled")
    papers = ctx.arxiv.search(args.query, min(args.max_results, MAX_ARXIV_RESULTS))
    if not papers:
        return ToolOutcome(f"No arxiv results for: {args.query}", True)
    eids, lines = [], []
    for p in papers:
        eid = ctx.evidence.add_abstract(p).eid
        eids.append(eid)
        lines.append(f"[{eid}] {p.arxiv_id} ({p.year}) {sanitise(p.title)}")
    return ToolOutcome("\n".join(lines), True, eids)


def _ingest_arxiv(args: BaseModel, ctx: ToolContext) -> ToolOutcome:
    assert isinstance(args, IngestArxivArgs)
    if not ctx.arxiv_enabled:
        raise ToolError("arxiv disabled")
    aid = args.arxiv_id
    if ctx.store.has_doc(aid):
        return ToolOutcome(f"{aid} already in library", True)
    if len(ctx.ingested) >= ctx.ingest_budget:
        raise ToolError(f"ingest budget of {ctx.ingest_budget} exhausted")
    known = {p.arxiv_id: p for p in ctx.arxiv.search(aid, 1)}
    path = ctx.arxiv.download_pdf(aid, ctx.papers_dir)
    paper = known.get(aid)
    meta = ctx.ingestor.ingest_path(
        path,
        doc_id=aid,
        origin="arxiv",
        title=paper.title if paper else None,
        authors=paper.authors if paper else (),
        year=paper.year if paper else None,
    )
    ctx.ingested.append(aid)
    n = sum(1 for c in ctx.store.all_chunks() if c.doc_id == meta.doc_id)
    return ToolOutcome(f"ingested {aid}: {n} chunks", True)


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            "search_library",
            "Hybrid search over the local library. Returns passages tagged with evidence ids.",
            SearchLibraryArgs,
            _search_library,
        )
    )
    reg.register(
        Tool(
            "read_chunk",
            "Read a library passage by evidence id together with its neighbouring chunks.",
            ReadChunkArgs,
            _read_chunk,
        )
    )
    reg.register(
        Tool(
            "search_arxiv",
            "Search arXiv; returns paper ids, titles, years and abstract evidence ids.",
            SearchArxivArgs,
            _search_arxiv,
        )
    )
    reg.register(
        Tool(
            "ingest_arxiv",
            "Download an arXiv paper and add it to the library (limited budget).",
            IngestArxivArgs,
            _ingest_arxiv,
        )
    )
    return reg
