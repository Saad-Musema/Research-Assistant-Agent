from datetime import datetime
from pathlib import Path

from research_agent.config import Settings
from research_agent.crew.base import Budget, BudgetExceeded
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Brief
from research_agent.crew.novelty import NoveltyCritic
from research_agent.crew.plan_messages import Direction, ResearchPlan
from research_agent.crew.strategist import Strategist
from research_agent.crew.supervisor import Crew
from research_agent.crew.tools import ToolContext, ToolRegistry
from research_agent.llm.base import LLM, LLMError, ReplayMiss
from research_agent.plans.store import PlanStore, new_plan_id
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Evidence

# Reusing a prior run's evidence leaves only the strategist and novelty calls.
FROM_RUN_MAX_LLM_CALLS = 8
# One novelty check is a query call plus a judge call.
NOVELTY_CALLS = 2


class PlanCrew:
    def __init__(
        self, llm: LLM, registry: ToolRegistry, ctx: ToolContext, settings: Settings
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.ctx = ctx
        self.settings = settings
        self.plan_path: Path | None = None

    def run(
        self,
        goal: str,
        recorder: RunRecorder,
        source_briefs: list[Brief],
        plan_id: str | None = None,
    ) -> ResearchPlan:
        s = self.settings
        self.ctx.evidence = EvidenceStore()
        self.ctx.ingested = []
        self.ctx.ingest_budget = s.scout_ingest_budget
        calls = min(s.plan_max_llm_calls, FROM_RUN_MAX_LLM_CALLS) if source_briefs else None
        budget = Budget(
            max_llm_calls=calls or s.plan_max_llm_calls, max_tool_steps=s.max_tool_steps
        )
        degraded: list[str] = []

        if source_briefs:
            self._reuse_evidence(recorder, source_briefs, degraded)
        else:
            self._gather(goal, recorder, budget, degraded)
        directions = self._propose(goal, recorder, budget, degraded)
        self._check_novelty(directions, recorder, budget, degraded)
        return self._finish(goal, recorder, source_briefs, directions, degraded, plan_id)

    def _gather(
        self, goal: str, recorder: RunRecorder, budget: Budget, degraded: list[str]
    ) -> None:
        if self.ctx.store.count_chunks() == 0 and not self.ctx.arxiv_enabled:
            return
        # Gathering gets what is left after the strategist and novelty checks are reserved.
        reserve = 1 + NOVELTY_CALLS * self.settings.plan_max_directions
        spend = Budget(
            max_llm_calls=max(1, budget.max_llm_calls - reserve),
            max_tool_steps=budget.max_tool_steps,
        )
        crew = Crew(self.llm, self.registry, self.ctx, self.settings)
        run = crew.start(goal, recorder, spend)
        try:
            crew.gather_evidence(run)
        except ReplayMiss:
            raise
        except BudgetExceeded:
            pass  # propose from whatever evidence exists
        except LLMError as e:
            degraded.append(f"gather: {type(e).__name__}")
        degraded.extend(run.degraded)
        budget.llm_calls += spend.llm_calls
        budget.tool_steps += spend.tool_steps

    def _reuse_evidence(
        self, recorder: RunRecorder, briefs: list[Brief], degraded: list[str]
    ) -> None:
        missing = 0
        with recorder.span(
            "tool",
            "librarian",
            {"name": "reuse_evidence", "arguments": {"run_ids": [b.run_id for b in briefs]}},
        ) as handle:
            for brief in briefs:
                for cited in brief.citations:
                    if not self._readd(cited):
                        missing += 1
            handle.output = f"{len(self.ctx.evidence.all())} passages reused"
        if missing:
            degraded.append(f"{missing} source citations no longer in the library")

    def _readd(self, cited: Evidence) -> bool:
        if cited.source == "arxiv":
            self.ctx.evidence.add_evidence(cited)
            return True
        chunk = self.ctx.store.get_chunk(cited.chunk_id)
        meta = self.ctx.store.get_doc(chunk.doc_id) if chunk else None
        if chunk is None or meta is None:
            return False
        self.ctx.evidence.add_chunk(chunk, meta)
        return True

    def _propose(
        self, goal: str, recorder: RunRecorder, budget: Budget, degraded: list[str]
    ) -> list[Direction]:
        s = self.settings
        if not self.ctx.evidence.all():
            degraded.append("no evidence to propose directions from")
            return []
        strategist = Strategist(self.llm, recorder, budget, s.temperature)
        try:
            directions = strategist.propose(goal, self.ctx.evidence, s.plan_max_directions)
        except ReplayMiss:
            raise
        except (LLMError, BudgetExceeded) as e:
            degraded.append(f"strategist: {type(e).__name__}")
            return []
        if not directions:
            degraded.append("strategist returned no valid directions")
        return directions

    def _check_novelty(
        self,
        directions: list[Direction],
        recorder: RunRecorder,
        budget: Budget,
        degraded: list[str],
    ) -> None:
        critic = NoveltyCritic(
            self.llm, recorder, budget, self.settings.temperature, self.ctx.arxiv_enabled
        )
        for n, direction in enumerate(directions):
            if budget.max_llm_calls - budget.llm_calls < NOVELTY_CALLS:
                skipped = ", ".join(d.id for d in directions[n:])
                degraded.append(f"budget exhausted before novelty check of {skipped}")
                return
            direction.novelty, direction.prior_work = critic.check(direction, self.ctx)

    def _finish(
        self,
        goal: str,
        recorder: RunRecorder,
        briefs: list[Brief],
        directions: list[Direction],
        degraded: list[str],
        plan_id: str | None = None,
    ) -> ResearchPlan:
        now = datetime.now().isoformat(timespec="seconds")
        plan = ResearchPlan(
            plan_id=plan_id or new_plan_id(),
            goal=goal,
            source_run_ids=[b.run_id for b in briefs],
            directions=directions,
            run_id=recorder.run_id,
            created_at=now,
            updated_at=now,
            degraded_reason="; ".join(dict.fromkeys(degraded)) or None,
            evidence=self._cited_evidence(directions),
        )
        recorder.record("final", "supervisor", goal, plan.model_dump(mode="json"))
        assert self.settings.plans_dir is not None
        self.plan_path = PlanStore(self.settings.plans_dir).save(plan)
        return plan

    def _cited_evidence(self, directions: list[Direction]) -> list[Evidence]:
        eids: set[str] = set()
        for d in directions:
            eids.update(d.eids)
            if d.novelty:
                eids.update(d.novelty.eids)
            eids.update(e for p in d.prior_work for e in p.eids)
        found = (self.ctx.evidence.get(e) for e in eids)
        return sorted((e for e in found if e), key=lambda e: int(e.eid[1:]))
