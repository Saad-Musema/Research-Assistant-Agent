from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from research_agent.crew.messages import Brief
from research_agent.crew.plan_messages import DirectionStatus
from research_agent.eval.runner import EvalReport
from research_agent.experiments.spec import (
    Backend,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentVerdict,
)
from research_agent.trace.recorder import Run


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    arxiv_enabled: bool = True


class AskResponse(BaseModel):
    run_id: str


class PlanRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=2000)
    arxiv_enabled: bool = True
    source_run_ids: list[str] = Field(default_factory=list, max_length=8)


class PlanResponse(BaseModel):
    run_id: str
    plan_id: str


class PlanSummary(BaseModel):
    plan_id: str
    goal: str
    created_at: str
    n_directions: int
    approved: int
    rejected: int


class DirectionPatch(BaseModel):
    status: DirectionStatus
    note: str | None = Field(default=None, max_length=2000)


class Health(BaseModel):
    provider: str
    model: str
    docs: int
    chunks: int
    replay: bool
    active_run_id: str | None = None
    active_kind: Literal["ask", "plan", "experiment"] | None = None
    active_plan_id: str | None = None
    active_experiment_id: str | None = None
    experiments_ready: bool = False


class ExperimentRequest(BaseModel):
    backend: Backend | None = None


class ExperimentResponse(BaseModel):
    run_id: str
    experiment_id: str


class ExperimentSummary(BaseModel):
    experiment_id: str
    plan_id: str
    direction_id: str
    status: ExperimentStatus
    verdict: ExperimentVerdict | None
    created_at: str


class ExperimentDetail(ExperimentRecord):
    code: dict[str, str] = Field(default_factory=dict)
    log_tail: str | None = None


class RunSummary(BaseModel):
    run_id: str
    question: str
    created_at: str
    status: Literal["supported", "partial", "refused"] | None
    totals: dict[str, float]
    kind: Literal["ask", "plan", "experiment"] = "ask"


class RunDetail(BaseModel):
    run: Run
    brief: Brief | None
    running: bool = False


class LibraryDoc(BaseModel):
    doc_id: str
    title: str
    origin: Literal["file", "arxiv", "experiment"]
    path: str | None
    authors: list[str]
    year: int | None
    n_chunks: int


class LibraryResponse(BaseModel):
    docs: list[LibraryDoc]


class ArxivRequest(BaseModel):
    ids: list[str] = Field(min_length=1)


class IngestReportOut(BaseModel):
    added: list[str]
    skipped: list[tuple[str, str]]


EvalReportOut = EvalReport
