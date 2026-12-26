from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Critique, Draft, Status
from research_agent.crew.text import cited_eids


def decide_status(draft: Draft, critique: Critique, evidence: EvidenceStore) -> Status:
    cited = {e for c in draft.claims for e in c.eids} | set(cited_eids(draft.answer_markdown))
    has_valid = any(evidence.get(e) for e in cited)
    if draft.refused or not has_valid:
        return "refused"
    clean = (
        bool(draft.claims)
        and len(critique.verdicts) == len(draft.claims)
        and all(v.supported for v in critique.verdicts)
        and not critique.invalid_citations
        and not critique.quote_mismatches
    )
    return "supported" if clean else "partial"
