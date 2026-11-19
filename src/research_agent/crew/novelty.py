from pydantic import BaseModel, Field, field_validator

from research_agent.crew.base import Budget, BudgetExceeded, structured_call
from research_agent.crew.evidence import PROMPT_EVIDENCE_CHARS
from research_agent.crew.plan_messages import Direction, Novelty, PriorWork, Scope, Verdict
from research_agent.crew.prompts import NOVELTY_JUDGE_PROMPT, NOVELTY_QUERY_PROMPT
from research_agent.crew.text import clean_eids
from research_agent.crew.tools import ToolContext
from research_agent.llm.base import LLM, LLMError, Message, ReplayMiss
from research_agent.trace.recorder import RunRecorder

MAX_QUERIES = 2
LIBRARY_K = 6
LIBRARY_MAX_PER_DOC = 2
ARXIV_RESULTS = 3


class Queries(BaseModel):
    queries: list[str] = Field(default_factory=list)


class JudgedPrior(BaseModel):
    eids: list[str]
    how_it_differs: str

    _clean_eids = field_validator("eids")(clean_eids)


class Judgement(BaseModel):
    verdict: Verdict
    reason: str
    eids: list[str] = Field(default_factory=list)
    prior_work: list[JudgedPrior] = Field(default_factory=list)

    _clean_eids = field_validator("eids")(clean_eids)


class NoveltyCritic:
    def __init__(
        self,
        llm: LLM,
        recorder: RunRecorder,
        budget: Budget,
        temperature: float = 0.2,
        arxiv_enabled: bool = True,
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature
        self.arxiv_enabled = arxiv_enabled

    @property
    def scope(self) -> Scope:
        return "library+arxiv" if self.arxiv_enabled else "library"

    def check(self, direction: Direction, ctx: ToolContext) -> tuple[Novelty, list[PriorWork]]:
        try:
            return self._check(direction, ctx)
        except ReplayMiss:
            raise
        except (LLMError, BudgetExceeded) as e:
            return self._unverified(type(e).__name__), []

    def _unverified(self, why: str, scope: Scope | None = None) -> Novelty:
        # Never claim novelty without a completed check.
        return Novelty(
            verdict="incremental",
            reason=f"not verified: {why}",
            eids=[],
            scope=scope or self.scope,
            verified=False,
        )

    def _check(self, direction: Direction, ctx: ToolContext) -> tuple[Novelty, list[PriorWork]]:
        queries = self._queries(direction)
        retrieved: list[str] = []
        library_ok = arxiv_ok = 0
        for q in queries:
            found = self._search_library(q, ctx)
            library_ok += found is not None
            retrieved.extend(found or [])
            if self.arxiv_enabled:
                found = self._search_arxiv(q, ctx)
                arxiv_ok += found is not None
                retrieved.extend(found or [])
        if library_ok == 0:
            return self._unverified("library search failed"), []
        # Scope names only the sources that were actually searched.
        scope: Scope = "library+arxiv" if arxiv_ok else "library"
        eids = list(dict.fromkeys(retrieved))
        if not eids:
            return (
                Novelty(verdict="novel", reason="no related work retrieved", eids=[], scope=scope),
                [],
            )
        return self._judge(direction, ctx, eids, scope)

    def _queries(self, direction: Direction) -> list[str]:
        messages = [
            Message(role="system", content=NOVELTY_QUERY_PROMPT),
            Message(role="user", content=_describe(direction)),
        ]
        out = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "novelty",
            messages,
            Queries,
            temperature=self.temperature,
        )
        cleaned = [q.strip() for q in out.queries if q.strip()]
        return list(dict.fromkeys(cleaned))[:MAX_QUERIES] or [direction.title]

    def _search_library(self, query: str, ctx: ToolContext) -> list[str] | None:
        args = {"query": query, "k": LIBRARY_K, "max_per_doc": LIBRARY_MAX_PER_DOC}
        with self.recorder.span(
            "tool", "novelty", {"name": "search_library", "arguments": args}
        ) as h:
            try:
                hits = ctx.retriever.search(query, k=LIBRARY_K, max_per_doc=LIBRARY_MAX_PER_DOC)
                eids: list[str] = []
                for hit in hits:
                    chunk = ctx.store.get_chunk(hit.chunk_id)
                    meta = ctx.store.get_doc(chunk.doc_id) if chunk else None
                    if chunk and meta:
                        eids.append(ctx.evidence.add_chunk(chunk, meta).eid)
            except Exception as e:  # noqa: BLE001 - a failed search is recorded, not fatal
                h.output = f"ERROR: {type(e).__name__}: {e}"
                return None
            h.output = f"{len(eids)} passages: {', '.join(eids)}" if eids else "no results"
            return eids

    def _search_arxiv(self, query: str, ctx: ToolContext) -> list[str] | None:
        args = {"query": query, "max_results": ARXIV_RESULTS}
        with self.recorder.span(
            "tool", "novelty", {"name": "search_arxiv", "arguments": args}
        ) as h:
            try:
                papers = ctx.arxiv.search(query, ARXIV_RESULTS)
                eids = [ctx.evidence.add_abstract(p).eid for p in papers]
            except Exception as e:  # noqa: BLE001 - a failed search is recorded, not fatal
                h.output = f"ERROR: {type(e).__name__}: {e}"
                return None
            h.output = f"{len(eids)} abstracts: {', '.join(eids)}" if eids else "no results"
            return eids

    def _judge(
        self, direction: Direction, ctx: ToolContext, eids: list[str], scope: Scope
    ) -> tuple[Novelty, list[PriorWork]]:
        rendered = ctx.evidence.render(eids, total_chars=PROMPT_EVIDENCE_CHARS)
        messages = [
            Message(role="system", content=NOVELTY_JUDGE_PROMPT),
            Message(
                role="user",
                content=f"Direction:\n{_describe(direction)}\n\nRetrieved evidence:\n{rendered}",
            ),
        ]
        out = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "novelty",
            messages,
            Judgement,
            temperature=self.temperature,
        )
        seen = set(eids)
        prior: list[PriorWork] = []
        for p in out.prior_work:
            valid = [e for e in p.eids if e in seen]
            if not valid or len(valid) != len(p.eids):
                continue
            first = ctx.evidence.get(valid[0])
            if first is None:
                continue
            prior.append(
                PriorWork(
                    doc_id=first.doc_id,
                    title=first.title,
                    eids=valid,
                    how_it_differs=p.how_it_differs,
                )
            )
        cited = [e for e in out.eids if e in seen]
        if out.verdict != "novel":
            cited = list(dict.fromkeys(cited + [e for p in prior for e in p.eids]))
            if not cited:
                return self._unverified("prior work not cited", scope), []
        return Novelty(verdict=out.verdict, reason=out.reason, eids=cited, scope=scope), prior


def _describe(d: Direction) -> str:
    return (
        f"Title: {d.title}\nSummary: {d.summary}\nHypothesis: {d.hypothesis}\n"
        f"Smallest experiment: {d.smallest_experiment}"
    )
