from pydantic import BaseModel

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.evidence import PROMPT_EVIDENCE_CHARS, EvidenceStore
from research_agent.crew.messages import Claim, ClaimVerdict, Critique, Draft
from research_agent.crew.prompts import CRITIC_PROMPT
from research_agent.crew.text import cited_eids, normalise, quoted_spans
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder


class JudgedVerdict(BaseModel):
    claim_index: int
    supported: bool
    reason: str = ""
    follow_up_query: str | None = None


class Verdicts(BaseModel):
    verdicts: list[JudgedVerdict]


def check_citations(draft: Draft, evidence: EvidenceStore) -> tuple[list[str], list[str]]:
    """Return (invalid_citations, quote_mismatches) for a draft."""
    cited = cited_eids(draft.answer_markdown)
    cited += [e for c in draft.claims for e in c.eids]
    invalid = [e for e in dict.fromkeys(cited) if evidence.get(e) is None]
    mismatches: list[str] = []
    for claim in draft.claims:
        sources = [normalise(ev.text) for e in claim.eids if (ev := evidence.get(e))]
        for span in quoted_spans(claim.text):
            if not any(span in s for s in sources):
                mismatches.append(span)
    return invalid, mismatches


class Critic:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def critique(self, draft: Draft, evidence: EvidenceStore) -> Critique:
        invalid, mismatches = check_citations(draft, evidence)
        judged = [
            (i, c) for i, c in enumerate(draft.claims) if any(evidence.get(e) for e in c.eids)
        ]
        verdicts: dict[int, ClaimVerdict] = {
            i: ClaimVerdict(claim=c.text, supported=False, reason="no valid citation")
            for i, c in enumerate(draft.claims)
        }
        if judged:
            by_number = self._judge(judged, evidence)
            for n, (i, c) in enumerate(judged, 1):
                found = by_number.get(n, [])
                if len(found) == 1:
                    v = found[0]
                    verdicts[i] = ClaimVerdict(
                        claim=c.text,
                        supported=v.supported,
                        reason=v.reason,
                        follow_up_query=v.follow_up_query,
                    )
                else:
                    verdicts[i] = ClaimVerdict(
                        claim=c.text, supported=False, reason="judge returned no verdict"
                    )
        return Critique(
            verdicts=[verdicts[i] for i in range(len(draft.claims))],
            invalid_citations=invalid,
            quote_mismatches=mismatches,
        )

    def _judge(
        self, judged: list[tuple[int, Claim]], evidence: EvidenceStore
    ) -> dict[int, list[JudgedVerdict]]:
        per_claim = max(PROMPT_EVIDENCE_CHARS // len(judged), 1200)
        blocks = []
        for n, (_, c) in enumerate(judged, 1):
            valid = [e for e in c.eids if evidence.get(e)]
            rendered = evidence.render(valid, total_chars=per_claim)
            blocks.append(f"Claim {n}: {c.text}\nCited evidence:\n{rendered}")
        messages = [
            Message(role="system", content=CRITIC_PROMPT),
            Message(role="user", content="\n\n".join(blocks)),
        ]
        out = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "critic",
            messages,
            Verdicts,
            temperature=self.temperature,
        )
        grouped: dict[int, list[JudgedVerdict]] = {}
        for v in out.verdicts:
            grouped.setdefault(v.claim_index, []).append(v)
        return grouped
