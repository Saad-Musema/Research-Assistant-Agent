from pydantic import BaseModel

from research_agent.crew.base import Budget
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import ComparisonRow
from research_agent.crew.prompts import ANALYST_PROMPT
from research_agent.llm.base import LLM, Message
from research_agent.llm.structured import chat_structured
from research_agent.trace.recorder import RunRecorder


class Rows(BaseModel):
    rows: list[ComparisonRow]


class Analyst:
    def __init__(self, llm: LLM, recorder: RunRecorder, budget: Budget) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget

    def compare(self, question: str, evidence: EvidenceStore) -> list[ComparisonRow]:
        messages = [
            Message(role="system", content=ANALYST_PROMPT),
            Message(role="user", content=f"Question: {question}\n\nEvidence:\n{evidence.render()}"),
        ]
        self.budget.charge_llm()
        with self.recorder.span("llm", "analyst", messages) as handle:
            rows = chat_structured(self.llm, messages, Rows)
            handle.output = rows.model_dump(mode="json")
        return [r for r in rows.rows if r.eids and all(evidence.get(e) for e in r.eids)]
