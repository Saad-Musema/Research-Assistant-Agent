from datetime import datetime
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, model_validator

from research_agent.app import Services, tool_context
from research_agent.config import Settings
from research_agent.crew.base import Budget
from research_agent.crew.novelty import NoveltyCritic
from research_agent.crew.plan_messages import Direction, Verdict
from research_agent.export.references import paper_key
from research_agent.llm.base import LLM
from research_agent.trace.recorder import RunRecorder

CALLS_PER_ITEM = 3


class NoveltyItem(BaseModel):
    id: str
    idea: str
    expected_verdict: Verdict
    expected_doc_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _done_before_needs_docs(self) -> "NoveltyItem":
        if self.expected_verdict == "done_before" and not self.expected_doc_ids:
            raise ValueError(f"{self.id}: done_before needs expected_doc_ids")
        return self


class NoveltyItemResult(BaseModel):
    id: str
    expected: Verdict
    got: Verdict
    reason: str
    prior_work: list[str]
    doc_recalled: bool
    not_verified: bool
    llm_calls: int


class NoveltyReport(BaseModel):
    config: dict[str, Any]
    n_items: int
    per_item: list[NoveltyItemResult]
    summary: dict[str, Any]


def load_novelty_dataset(path: Path) -> list[NoveltyItem]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: dataset must be a YAML list of items")  # noqa: TRY004
    items = [NoveltyItem.model_validate(r) for r in raw]
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"duplicate item id: {item.id}")
        seen.add(item.id)
    return items


def _direction(item: NoveltyItem) -> Direction:
    return Direction(
        id=item.id,
        title=item.idea[:80],
        summary=item.idea,
        hypothesis=item.idea,
        falsifying_experiment="",
        smallest_experiment="Not specified.",
        baselines=[],
        metrics=[],
        ablations=[],
        confounds=[],
        eids=[],
    )


def _rate(hits: list[bool]) -> float | None:
    return sum(hits) / len(hits) if hits else None


def summarize_novelty(results: list[NoveltyItemResult], model: str) -> dict[str, Any]:
    done = [r for r in results if r.expected == "done_before"]
    return {
        # an unverified verdict never counts as correct
        "verdict_accuracy": _rate([r.got == r.expected and not r.not_verified for r in results]),
        "done_before_recall": _rate([r.doc_recalled for r in done]),
        "false_novel_rate": _rate([r.got == "novel" for r in done]),
        "not_verified_count": sum(r.not_verified for r in results),
        "n_items": len(results),
        "llm_calls": sum(r.llm_calls for r in results),
        "model": model,
    }


def run_novelty_eval(
    items: list[NoveltyItem],
    settings: Settings,
    *,
    llm: LLM,
    services: Services,
    arxiv_enabled: bool = False,
    replay: bool = False,
    dataset: str | None = None,
) -> NoveltyReport:
    results: list[NoveltyItemResult] = []
    for item in items:
        ctx = tool_context(settings, services, ingest_budget=0, arxiv_enabled=arxiv_enabled)
        budget = Budget(max_llm_calls=CALLS_PER_ITEM, max_tool_steps=CALLS_PER_ITEM * 4)
        recorder = RunRecorder(item.idea, {"kind": "eval-novelty", "item": item.id})
        critic = NoveltyCritic(llm, recorder, budget, settings.temperature, arxiv_enabled)
        novelty, prior = critic.check(_direction(item), ctx)
        doc_ids = list(dict.fromkeys(p.doc_id for p in prior))
        results.append(
            NoveltyItemResult(
                id=item.id,
                expected=item.expected_verdict,
                got=novelty.verdict,
                reason=novelty.reason,
                prior_work=doc_ids,
                doc_recalled=bool(
                    {paper_key(d) for d in doc_ids} & {paper_key(d) for d in item.expected_doc_ids}
                ),
                not_verified=not novelty.verified,
                llm_calls=budget.llm_calls,
            )
        )
    summary = summarize_novelty(results, llm.model)
    path = settings.runs_dir / f"eval-novelty-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    config: dict[str, Any] = {
        "model": llm.model,
        "provider": settings.provider,
        "arxiv_enabled": arxiv_enabled,
        "replay": replay,
        "temperature": settings.temperature,
        "dataset": dataset,
        "report_path": str(path),
    }
    report = NoveltyReport(config=config, n_items=len(items), per_item=results, summary=summary)
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def report_path(report: NoveltyReport) -> Path:
    return Path(report.config["report_path"])
