from pydantic import BaseModel

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.evidence import PROMPT_EVIDENCE_CHARS, EvidenceStore
from research_agent.crew.messages import ComparisonRow
from research_agent.crew.prompts import ANALYST_PROMPT
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder


class Rows(BaseModel):
    rows: list[ComparisonRow]


class Analyst:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def compare(
        self, question: str, evidence: EvidenceStore, priority: list[str] | None = None
    ) -> list[ComparisonRow]:
        shown = evidence.render(total_chars=PROMPT_EVIDENCE_CHARS, first=priority, query=question)
        messages = [
            Message(role="system", content=ANALYST_PROMPT),
            Message(role="user", content=f"Question: {question}\n\nEvidence:\n{shown}"),
        ]
        rows = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "analyst",
            messages,
            Rows,
            temperature=self.temperature,
        )
        return [r for r in rows.rows if r.eids and all(evidence.get(e) for e in r.eids)]
