from pydantic import BaseModel

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import ClaimVerdict, Critique, Draft
from research_agent.crew.prompts import CRITIC_PROMPT
from research_agent.crew.text import cited_eids, normalise, quoted_spans
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder


class Verdicts(BaseModel):
    verdicts: list[ClaimVerdict]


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
    def __init__(self, llm: LLM, recorder: RunRecorder, budget: Budget) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget

    def critique(self, draft: Draft, evidence: EvidenceStore) -> Critique:
        invalid, mismatches = check_citations(draft, evidence)
        judged = [(i, c) for i, c in enumerate(draft.claims) if any(evidence.get(e) for e in c.eids)]
        verdicts: dict[int, ClaimVerdict] = {
            i: ClaimVerdict(claim=c.text, supported=False, reason="no valid citation")
            for i, c in enumerate(draft.claims)
        }
        if judged:
            blocks = []
            for n, (_, c) in enumerate(judged, 1):
                valid = [e for e in c.eids if evidence.get(e)]
                blocks.append(f"Claim {n}: {c.text}\nCited evidence:\n{evidence.render(valid)}")
            messages = [
                Message(role="system", content=CRITIC_PROMPT),
                Message(role="user", content="\n\n".join(blocks)),
            ]
            out = structured_call(
                self.llm, self.recorder, self.budget, "critic", messages, Verdicts
            )
            for k, (i, c) in enumerate(judged):
                if k < len(out.verdicts):
                    v = out.verdicts[k]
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
