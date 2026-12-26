from pydantic import BaseModel, field_validator

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.evidence import PROMPT_EVIDENCE_CHARS, EvidenceStore
from research_agent.crew.plan_messages import Direction
from research_agent.crew.prompts import STRATEGIST_PROMPT
from research_agent.crew.text import clean_eids
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder


class ProposedDirection(BaseModel):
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

    _clean_eids = field_validator("eids")(clean_eids)


class Proposals(BaseModel):
    directions: list[ProposedDirection]


class Strategist:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def propose(self, goal: str, evidence: EvidenceStore, max_directions: int) -> list[Direction]:
        if not evidence.all() or max_directions < 1:
            return []
        messages = [
            Message(role="system", content=STRATEGIST_PROMPT),
            Message(
                role="user",
                content=(
                    f"Goal: {goal}\nPropose at most {max_directions} directions.\n"
                    f"Evidence:\n{evidence.render(total_chars=PROMPT_EVIDENCE_CHARS)}"
                ),
            ),
        ]
        out = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "strategist",
            messages,
            Proposals,
            temperature=self.temperature,
        )
        directions: list[Direction] = []
        for p in out.directions:
            eids = [e for e in p.eids if evidence.get(e)]
            if not eids:
                continue
            directions.append(
                Direction(
                    **p.model_dump(exclude={"eids"}),
                    id=f"d{len(directions) + 1}",
                    eids=eids,
                )
            )
            if len(directions) == max_directions:
                break
        return directions
