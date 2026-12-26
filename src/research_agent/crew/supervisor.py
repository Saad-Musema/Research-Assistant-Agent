from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count

from research_agent.config import Settings
from research_agent.crew.analyst import Analyst
from research_agent.crew.base import Budget, BudgetExceeded, ToolAgent, structured_call
from research_agent.crew.critic import Critic, check_citations
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.librarian import make_librarian
from research_agent.crew.messages import (
    AgentResult,
    AgentTask,
    Brief,
    ClaimVerdict,
    ComparisonRow,
    Critique,
    Draft,
    Plan,
    SubQuestion,
)
from research_agent.crew.prompts import PLANNER_PROMPT
from research_agent.crew.scout import make_scout
from research_agent.crew.status import decide_status
from research_agent.crew.text import cited_eids
from research_agent.crew.tools import ToolContext, ToolRegistry
from research_agent.crew.writer import Writer
from research_agent.llm.base import LLM, LLMError, Message, ReplayMiss
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Evidence

# Which agents handle a route, in order. The Librarian follows the Scout so that
# newly ingested chunks are found.
ROUTES: dict[str, tuple[str, ...]] = {
    "library": ("librarian",),
    "arxiv": ("scout", "librarian"),
    "both": ("librarian", "scout"),
}
MAX_FOLLOW_UPS = 3


@dataclass
class _Run:
    """Everything one `Crew.run` shares across stages."""

    question: str
    recorder: RunRecorder
    budget: Budget
    librarian: ToolAgent
    scout: ToolAgent
    analyst: Analyst
    writer: Writer
    critic: Critic
    task_ids: count = field(default_factory=lambda: count(1))
    comparison: list[ComparisonRow] = field(default_factory=list)
    found: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)


class Crew:
    def __init__(
        self, llm: LLM, registry: ToolRegistry, ctx: ToolContext, settings: Settings
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.ctx = ctx
        self.settings = settings

    def run(self, question: str, recorder: RunRecorder) -> Brief:
        self.ctx.evidence = EvidenceStore()
        self.ctx.ingested = []
        self.ctx.ingest_budget = self.settings.scout_ingest_budget
        run = self.start(question, recorder)
        if not self._nothing_to_search():
            self._research(run)
        draft = self._write(run, [])
        critique = self._review(run, draft)
        draft, critique = self._correct(run, draft, critique)
        return self._finish(run, draft, critique)

    def start(self, question: str, recorder: RunRecorder, budget: Budget | None = None) -> _Run:
        s = self.settings
        budget = budget or Budget(max_llm_calls=s.max_llm_calls, max_tool_steps=s.max_tool_steps)
        args = (self.llm, self.registry, recorder, budget)
        return _Run(
            question=question,
            recorder=recorder,
            budget=budget,
            librarian=make_librarian(*args, s.agent_max_steps, s.temperature),
            scout=make_scout(*args, s.agent_max_steps, s.temperature),
            analyst=Analyst(self.llm, recorder, budget, s.temperature),
            writer=Writer(self.llm, recorder, budget, s.temperature),
            critic=Critic(self.llm, recorder, budget, s.temperature),
        )

    def _research(self, run: _Run) -> None:
        try:
            plan = self.gather_evidence(run)
            self._compare(run, plan)
        except BudgetExceeded:
            pass  # write from whatever evidence exists

    def gather_evidence(self, run: _Run) -> Plan:
        """Plan sub-questions for `run.question`, then collect evidence into `ctx.evidence`."""
        plan = self._plan(run)
        self._gather(run, plan)
        return plan

    def _nothing_to_search(self) -> bool:
        return self.ctx.store.count_chunks() == 0 and not self.ctx.arxiv_enabled

    # Stage 1: plan

    def _plan(self, run: _Run) -> Plan:
        fallback = Plan(sub_questions=[SubQuestion(id="q1", text=run.question, route="library")])
        with run.recorder.span("plan", "supervisor", run.question) as handle:
            try:
                messages = [
                    Message(role="system", content=PLANNER_PROMPT),
                    Message(role="user", content=run.question),
                ]
                plan = structured_call(
                    self.llm,
                    run.recorder,
                    run.budget,
                    "planner",
                    messages,
                    Plan,
                    temperature=self.settings.temperature,
                )
                output: dict[str, object] = {}
            except ReplayMiss:
                raise
            except (LLMError, BudgetExceeded) as e:
                plan, output = fallback, {"fallback": f"{type(e).__name__}: {e}"}
                if isinstance(e, LLMError):
                    run.degraded.append("planner: LLMError")
            plan = self._restrict_routes(plan)
            handle.output = {**plan.model_dump(mode="json"), **output}
        return plan

    def _restrict_routes(self, plan: Plan) -> Plan:
        if self.ctx.arxiv_enabled:
            return plan
        subs = [q.model_copy(update={"route": "library"}) for q in plan.sub_questions]
        return plan.model_copy(update={"sub_questions": subs})

    # Stage 2: gather evidence

    def _gather(self, run: _Run, plan: Plan) -> None:
        for sub in plan.sub_questions:
            for agent_name in ROUTES[sub.route]:
                if run.budget.exhausted():
                    return
                agent = run.scout if agent_name == "scout" else run.librarian
                self._delegate(run, agent, f"{sub.text}\nGather evidence; cite E-ids.", sub.id)

    def _delegate(
        self, run: _Run, agent: ToolAgent, instruction: str, sub_id: str | None = None
    ) -> AgentResult:
        result = self._handoff(
            run,
            agent.name,
            instruction,
            lambda task: agent.run(task, self.ctx),
            lambda task, result: result,
            sub_id,
        )
        run.found.extend(e for e in result.evidence_ids if e not in run.found)
        return result

    # Stage 3: compare

    def _compare(self, run: _Run, plan: Plan) -> None:
        if not (plan.needs_comparison and len(self._library_docs()) >= 2):
            return
        run.comparison = self._handoff(
            run,
            "analyst",
            "Compare the papers in the evidence.",
            lambda task: self._compare_or_skip(run),
            lambda task, rows: AgentResult(
                task_id=task.task_id,
                agent="analyst",
                summary=f"{len(rows)} comparison rows",
                evidence_ids=sorted({e for r in rows for e in r.eids}, key=_eid_num),
                ok=True,
            ),
        )

    def _compare_or_skip(self, run: _Run) -> list[ComparisonRow]:
        try:
            return run.analyst.compare(run.question, self.ctx.evidence, run.found)
        except ReplayMiss:
            raise
        except LLMError:
            run.degraded.append("analyst: LLMError")
            return []

    def _library_docs(self) -> set[str]:
        return {e.doc_id for e in self.ctx.evidence.all() if e.source == "library"}

    # Stage 4: write and review

    def _write(self, run: _Run, unsupported: list[str]) -> Draft:
        # Writer calls may overrun the budget (they are still counted) so a run ends with a draft.
        return self._handoff(
            run,
            "writer",
            f"Answer the question: {run.question}",
            lambda task: self._write_or_refuse(run, unsupported),
            lambda task, draft: AgentResult(
                task_id=task.task_id,
                agent="writer",
                summary=f"{len(draft.claims)} claims, refused={draft.refused}",
                evidence_ids=_draft_eids(draft),
                ok=not draft.refused,
            ),
        )

    def _write_or_refuse(self, run: _Run, unsupported: list[str]) -> Draft:
        try:
            return run.writer.write(
                run.question,
                self.ctx.evidence,
                run.comparison,
                [],
                unsupported or None,
                allow_overrun=True,
                priority=run.found,
            )
        except ReplayMiss:
            raise
        except LLMError as e:
            run.degraded.append("writer: LLMError")
            return Draft(
                answer_markdown=f"The crew could not compose an answer ({type(e).__name__}).",
                claims=[],
                gaps=[run.question],
                refused=True,
            )

    def _review(self, run: _Run, draft: Draft) -> Critique:
        critique = self._handoff(
            run,
            "critic",
            "Check each claim against its cited evidence.",
            lambda task: self._critique_or_unverified(run, draft),
            lambda task, c: AgentResult(
                task_id=task.task_id,
                agent="critic",
                summary=f"{sum(not v.supported for v in c.verdicts)} of {len(c.verdicts)} "
                "claims unsupported",
                evidence_ids=[],
                ok=all(v.supported for v in c.verdicts),
            ),
        )
        run.recorder.record("critique", "critic", draft, critique)
        return critique

    def _critique_or_unverified(self, run: _Run, draft: Draft) -> Critique:
        try:
            return run.critic.critique(draft, self.ctx.evidence)
        except ReplayMiss:
            raise
        except (BudgetExceeded, LLMError) as e:
            reason = "budget exhausted" if isinstance(e, BudgetExceeded) else type(e).__name__
            if isinstance(e, LLMError):
                run.degraded.append("critic: LLMError")
            invalid, mismatches = check_citations(draft, self.ctx.evidence)
            verdicts = [
                ClaimVerdict(claim=c.text, supported=False, reason=f"not verified: {reason}")
                for c in draft.claims
            ]
            return Critique(
                verdicts=verdicts, invalid_citations=invalid, quote_mismatches=mismatches
            )

    # Stage 5: one bounded correction round

    def _correct(self, run: _Run, draft: Draft, critique: Critique) -> tuple[Draft, Critique]:
        corrections = 0
        while corrections < self.settings.max_corrections and not _exhausted(run.budget):
            unsupported = [v for v in critique.verdicts if not v.supported]
            if not unsupported:
                break
            corrections += 1
            for query, claim in _follow_ups(unsupported):
                self._delegate(
                    run,
                    run.librarian,
                    f"Find evidence for or against: {claim}. Query hint: {query}",
                )
            draft = self._write(run, [v.claim for v in unsupported])
            critique = self._review(run, draft)
        return draft, critique

    # Stage 6: brief

    def _finish(self, run: _Run, draft: Draft, critique: Critique) -> Brief:
        brief = Brief(
            run_id=run.recorder.run_id,
            question=run.question,
            answer_markdown=draft.answer_markdown,
            status=decide_status(draft, critique, self.ctx.evidence),
            citations=self._citations(_draft_eids(draft)),
            comparison=run.comparison,
            gaps=draft.gaps,
            unsupported_claims=[v.claim for v in critique.verdicts if not v.supported],
            cited_eids_raw=_raw_eids(draft),
            degraded_reason=", ".join(dict.fromkeys(run.degraded)) or None,
        )
        run.recorder.record("final", "supervisor", run.question, brief)
        return brief

    def _citations(self, eids: list[str]) -> list[Evidence]:
        found = (self.ctx.evidence.get(e) for e in eids)
        return [e for e in found if e is not None]

    # Handoff recording

    def _handoff[T](
        self,
        run: _Run,
        agent: str,
        instruction: str,
        work: Callable[[AgentTask], T],
        to_result: Callable[[AgentTask, T], AgentResult],
        sub_id: str | None = None,
    ) -> T:
        """Run one typed task and record it as a handoff step."""
        task = AgentTask(
            task_id=f"t{next(run.task_ids)}",
            agent=agent,  # type: ignore[arg-type]
            instruction=instruction,
            sub_question_id=sub_id,
        )
        with run.recorder.span("handoff", agent, task) as handle:
            out = work(task)
            handle.output = to_result(task, out)
        return out


def _draft_eids(draft: Draft) -> list[str]:
    eids = [*cited_eids(draft.answer_markdown), *(e for c in draft.claims for e in c.eids)]
    return sorted(set(eids), key=_eid_num)


def _raw_eids(draft: Draft) -> list[str]:
    """Every E-id the draft cites, unfiltered, in order of appearance."""
    eids = [*cited_eids(draft.answer_markdown), *(e for c in draft.claims for e in c.eids)]
    return list(dict.fromkeys(eids))


def _eid_num(eid: str) -> int:
    return int(eid[1:]) if eid[1:].isdigit() else 0


def _exhausted(budget: Budget) -> bool:
    return budget.exhausted()


def _follow_ups(unsupported: list[ClaimVerdict]) -> list[tuple[str, str]]:
    """Up to MAX_FOLLOW_UPS distinct (query, claim) pairs."""
    seen: dict[str, str] = {}
    for v in unsupported:
        seen.setdefault(v.follow_up_query or v.claim, v.claim)
    return list(seen.items())[:MAX_FOLLOW_UPS]
