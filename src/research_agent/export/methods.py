from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from research_agent.crew.messages import Brief, ClaimVerdict
from research_agent.trace.recorder import Run

_RETRIEVAL_KEYS = ("embedding_model", "rrf_k", "retrieval_k", "retrieval_max_per_doc")


@dataclass(frozen=True)
class MethodsSummary:
    model: str
    provider: str
    retrieval: dict[str, Any]
    llm_calls: int
    cached_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    claims_total: int
    claims_supported: int
    created_at: str


def critique_verdicts(run: Run) -> list[ClaimVerdict]:
    """Verdicts of the last critique step; empty when the run never reached a critic."""
    for step in reversed(run.steps):
        if step.kind == "critique" and isinstance(step.output, dict):
            raw = step.output.get("verdicts") or []
            out: list[ClaimVerdict] = []
            for v in raw:
                try:
                    out.append(ClaimVerdict.model_validate(v))
                except ValidationError:
                    continue
            return out
    return []


def methods_summary(brief: Brief, run: Run) -> MethodsSummary:
    totals = run.totals
    verdicts = critique_verdicts(run)
    return MethodsSummary(
        model=str(run.config.get("model") or ""),
        provider=str(run.config.get("provider") or ""),
        retrieval={k: run.config[k] for k in _RETRIEVAL_KEYS if k in run.config},
        llm_calls=int(totals.get("llm_calls", 0)),
        cached_calls=int(totals.get("cached_calls", 0)),
        tool_calls=int(totals.get("tool_calls", 0)),
        input_tokens=int(totals.get("input_tokens", 0)),
        output_tokens=int(totals.get("output_tokens", 0)),
        latency_s=round(totals.get("latency_ms", 0.0) / 1000, 1),
        claims_total=len(verdicts),
        claims_supported=sum(1 for v in verdicts if v.supported),
        created_at=run.created_at,
    )
