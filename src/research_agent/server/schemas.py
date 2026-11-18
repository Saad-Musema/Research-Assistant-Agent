from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from research_agent.crew.messages import Brief
from research_agent.eval.runner import EvalReport
from research_agent.trace.recorder import Run


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    arxiv_enabled: bool = True


class AskResponse(BaseModel):
    run_id: str


class Health(BaseModel):
    provider: str
    model: str
    docs: int
    chunks: int
    replay: bool
    active_run_id: str | None = None


class RunSummary(BaseModel):
    run_id: str
    question: str
    created_at: str
    status: Literal["supported", "partial", "refused"] | None
    totals: dict[str, float]


class RunDetail(BaseModel):
    run: Run
    brief: Brief | None
    running: bool = False


class LibraryDoc(BaseModel):
    doc_id: str
    title: str
    origin: Literal["file", "arxiv"]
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
