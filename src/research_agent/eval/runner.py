import statistics
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from research_agent.app import Services, ask
from research_agent.config import Settings
from research_agent.eval.dataset import EvalItem
from research_agent.eval.metrics import (
    aggregate,
    citation_precision,
    citation_validity,
    doc_recall,
    percentile,
    refusal_correct,
)
from research_agent.llm.base import LLM
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Evidence

METRICS = ("doc_recall", "citation_validity", "citation_precision", "refusal_correct")


class ItemResult(BaseModel):
    item_id: str
    repeat: int
    status: str
    doc_recall: float | None = None
    citation_validity: float | None = None
    citation_precision: float | None = None
    refusal_correct: float | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    cached_calls: int = 0
    degraded: str | None = None
    run_id: str | None = None
    error: str | None = None


class EvalReport(BaseModel):
    config: dict[str, Any]
    repeats: int
    n_items: int
    per_item: list[ItemResult]
    summary: dict[str, Any]


def _run_one(
    item: EvalItem,
    repeat: int,
    settings: Settings,
    llm: LLM,
    services: Services,
    arxiv_enabled: bool,
) -> ItemResult:
    sink: list[Evidence] = []
    t0 = time.perf_counter()
    try:
        brief, trace_path = ask(
            settings,
            item.question,
            llm=llm,
            services=services,
            arxiv_enabled=arxiv_enabled,
            evidence_sink=sink,
            tags={"eval_item": item.id},
        )
        run = RunRecorder.load(trace_path)
    except Exception as e:  # noqa: BLE001 - one failing item must not stop the eval
        return ItemResult(
            item_id=item.id,
            repeat=repeat,
            status="error",
            refusal_correct=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000,
            error=f"{type(e).__name__}: {e}",
        )
    latency_ms = (time.perf_counter() - t0) * 1000
    totals = run.totals
    llm_steps = [s for s in run.steps if s.kind == "llm"]
    expected = set(item.expected_doc_ids)
    retrieved = {e.doc_id for e in sink if e.source == "library"}
    valid = {e.eid for e in sink}
    library_cites = [c for c in brief.citations if c.source == "library"]
    correct = refusal_correct(item.answerable, brief.status, bool(library_cites))
    return ItemResult(
        item_id=item.id,
        repeat=repeat,
        status=brief.status,
        doc_recall=doc_recall(retrieved, expected),
        citation_validity=citation_validity(brief.cited_eids_raw, valid),
        citation_precision=citation_precision({c.doc_id for c in library_cites}, expected),
        refusal_correct=float(correct and brief.degraded_reason is None),
        latency_ms=latency_ms,
        input_tokens=int(totals.get("input_tokens", 0)),
        output_tokens=int(totals.get("output_tokens", 0)),
        llm_calls=len(llm_steps),
        cached_calls=sum(
            1 for s in llm_steps if isinstance(s.output, dict) and s.output.get("cached")
        ),
        degraded=brief.degraded_reason,
        run_id=brief.run_id,
    )


def summarize(results: list[ItemResult]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in METRICS:
        # mean within each repeat first, so std reflects run-to-run variance, not item mix
        per_repeat: list[float | None] = []
        for rep in sorted({r.repeat for r in results}):
            vals = [getattr(r, name) for r in results if r.repeat == rep]
            vals = [v for v in vals if v is not None]
            per_repeat.append(statistics.fmean(vals) if vals else None)
        mean, std, n = aggregate(per_repeat)
        summary[name] = {"mean": mean, "std": std, "n": n}
    ok = [r for r in results if r.error is None]
    lat = [r.latency_ms for r in ok]
    summary["latency_p50_ms"] = percentile(lat, 50) if lat else 0.0
    summary["latency_p95_ms"] = percentile(lat, 95) if lat else 0.0
    summary["mean_input_tokens"] = statistics.fmean(r.input_tokens for r in ok) if ok else 0.0
    summary["mean_output_tokens"] = statistics.fmean(r.output_tokens for r in ok) if ok else 0.0
    summary["errors"] = len(results) - len(ok)
    summary["degraded"] = sum(1 for r in results if r.degraded is not None)
    llm_total = sum(r.llm_calls for r in ok)
    summary["cached_fraction"] = sum(r.cached_calls for r in ok) / llm_total if llm_total else 0.0
    for status, count in sorted(Counter(r.status for r in results).items()):
        summary[f"status_{status}"] = count
    return summary


def run_eval(
    items: list[EvalItem],
    settings: Settings,
    *,
    llm_factory: Callable[[int], LLM],
    services: Services,
    repeats: int = 3,
    concurrency: int = 2,
    arxiv_enabled: bool = False,
    replay: bool = False,
    dataset: str | None = None,
) -> EvalReport:
    llms = [llm_factory(r) for r in range(repeats)]
    jobs = [(item, r) for r in range(repeats) for item in items]
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(_run_one, item, r, settings, llms[r], services, arxiv_enabled)
            for item, r in jobs
        ]
        results = [f.result() for f in futures]
    path = settings.runs_dir / f"eval-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    config: dict[str, Any] = {
        "model": llms[0].model if llms else settings.model,
        "provider": settings.provider,
        "arxiv_enabled": arxiv_enabled,
        "concurrency": concurrency,
        "replay": replay,
        "temperature": settings.temperature,
        "dataset": dataset,
        "salt_scheme": "'' for repeat 0, 'repeat-<r>' after",
        "report_path": str(path),
    }
    report = EvalReport(
        config=config,
        repeats=repeats,
        n_items=len(items),
        per_item=results,
        summary=summarize(results),
    )
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def report_path(report: EvalReport) -> Path:
    return Path(report.config["report_path"])
