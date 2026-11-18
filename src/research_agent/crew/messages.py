from typing import Literal

from pydantic import BaseModel, Field, field_validator

from research_agent.crew.text import clean_eids
from research_agent.types import Evidence

Status = Literal["supported", "partial", "refused"]


class SubQuestion(BaseModel):
    id: str
    text: str
    route: Literal["library", "arxiv", "both"]


class Plan(BaseModel):
    sub_questions: list[SubQuestion] = Field(min_length=1, max_length=4)
    needs_comparison: bool = False


class AgentTask(BaseModel):
    task_id: str
    agent: Literal["librarian", "scout", "analyst", "writer", "critic"]
    instruction: str
    sub_question_id: str | None = None


class AgentResult(BaseModel):
    task_id: str
    agent: str
    summary: str
    evidence_ids: list[str]
    ok: bool
    error: str | None = None


class ComparisonRow(BaseModel):
    paper: str
    method: str
    data: str
    result: str
    eids: list[str]

    _clean_eids = field_validator("eids")(clean_eids)


class Claim(BaseModel):
    text: str
    eids: list[str]

    _clean_eids = field_validator("eids")(clean_eids)


class Draft(BaseModel):
    answer_markdown: str
    claims: list[Claim]
    gaps: list[str] = Field(default_factory=list)
    refused: bool = False


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    reason: str
    follow_up_query: str | None = None


class Critique(BaseModel):
    verdicts: list[ClaimVerdict]
    invalid_citations: list[str] = Field(default_factory=list)
    quote_mismatches: list[str] = Field(default_factory=list)


class Brief(BaseModel):
    run_id: str
    question: str
    answer_markdown: str
    status: Status
    citations: list[Evidence]
    comparison: list[ComparisonRow] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    cited_eids_raw: list[str] = Field(default_factory=list)
    degraded_reason: str | None = None
