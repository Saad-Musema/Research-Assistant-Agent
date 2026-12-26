from research_agent.crew.base import Budget, structured_call
from research_agent.crew.evidence import PROMPT_EVIDENCE_CHARS, EvidenceStore
from research_agent.crew.messages import ComparisonRow, Draft
from research_agent.crew.prompts import WRITER_PROMPT
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder

NO_EVIDENCE = "No supporting evidence found in the library or arXiv for this question."


class Writer:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def write(
        self,
        question: str,
        evidence: EvidenceStore,
        comparison: list[ComparisonRow],
        gaps_hint: list[str],
        unsupported: list[str] | None = None,
        *,
        allow_overrun: bool = False,
        priority: list[str] | None = None,
    ) -> Draft:
        if not evidence.all():
            return Draft(answer_markdown=NO_EVIDENCE, claims=[], gaps=[question], refused=True)
        parts = [
            f"Question: {question}",
            "Evidence:\n"
            + evidence.render(total_chars=PROMPT_EVIDENCE_CHARS, first=priority, query=question),
        ]
        if comparison:
            rows = "\n".join(
                f"- {r.paper}: method={r.method}; data={r.data}; result={r.result} "
                f"[{', '.join(r.eids)}]"
                for r in comparison
            )
            parts.append(f"Comparison table (cite its E-ids):\n{rows}")
        if gaps_hint:
            parts.append("Known gaps:\n" + "\n".join(f"- {g}" for g in gaps_hint))
        if unsupported:
            listed = "\n".join(f"- {u}" for u in unsupported)
            parts.append(
                "These claims were rejected as unsupported by their evidence. "
                f"Drop them or re-support them with different evidence:\n{listed}"
            )
        messages = [
            Message(role="system", content=WRITER_PROMPT),
            Message(role="user", content="\n\n".join(parts)),
        ]
        return structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "writer",
            messages,
            Draft,
            allow_overrun,
            self.temperature,
        )
