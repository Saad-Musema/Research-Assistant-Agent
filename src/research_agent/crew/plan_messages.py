from typing import Literal

from pydantic import BaseModel, Field, field_validator

from research_agent.crew.text import clean_eids
from research_agent.types import Evidence

Verdict = Literal["novel", "incremental", "done_before"]
Scope = Literal["library", "library+arxiv"]
DirectionStatus = Literal["draft", "approved", "rejected"]


class PriorWork(BaseModel):
    doc_id: str
    title: str
    eids: list[str]
    how_it_differs: str

    _clean_eids = field_validator("eids")(clean_eids)


class Novelty(BaseModel):
    verdict: Verdict
    reason: str
    eids: list[str]
    scope: Scope
    verified: bool = True

    @property
    def why_unverified(self) -> str:
        return self.reason.removeprefix("not verified:").strip()

    _clean_eids = field_validator("eids")(clean_eids)


class Direction(BaseModel):
    id: str
    title: str
    summary: str
    hypothesis: str
    falsifying_experiment: str
    smallest_experiment: str
    baselines: list[str]
    metrics: list[str]
    ablations: list[str]
    confounds: list[str]
    eids: list[str]
    novelty: Novelty | None = None
    prior_work: list[PriorWork] = Field(default_factory=list)
    status: DirectionStatus = "draft"
    note: str | None = None
    experiment_id: str | None = None
    experiment_verdict: (
        Literal["supported", "refuted", "inconclusive", "invalid", "failed"] | None
    ) = None

    _clean_eids = field_validator("eids")(clean_eids)


class ResearchPlan(BaseModel):
    plan_id: str
    goal: str
    source_run_ids: list[str]
    directions: list[Direction]
    run_id: str
    created_at: str
    updated_at: str
    degraded_reason: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
