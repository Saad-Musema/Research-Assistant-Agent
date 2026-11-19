from pathlib import Path

from research_agent.crew.messages import Brief
from research_agent.trace.recorder import Run, Step
from research_agent.types import DocMeta, Evidence

KIRK = DocMeta(
    "1612.00796",
    "Overcoming catastrophic forgetting in neural networks",
    "arxiv",
    None,
    ("James Kirkpatrick", "Razvan Pascanu"),
    2016,
)
LOCAL = DocMeta("notes.txt", "My notes", "file", "papers/notes.txt")


def ev(eid: str, doc_id: str, page: int | None, title: str = "T") -> Evidence:
    src = "arxiv" if doc_id == KIRK.doc_id else "library"
    return Evidence(eid, f"{doc_id}:{eid}", doc_id, title, page, "text", src)  # type: ignore[arg-type]


def make_brief(
    answer: str = "x [E3] y [E1]",
    status: str = "supported",
    citations: list[Evidence] | None = None,
    gaps: list[str] | None = None,
) -> Brief:
    if citations is None:
        citations = [ev("E1", KIRK.doc_id, 4), ev("E3", LOCAL.doc_id, None)]
    return Brief(
        run_id="r1",
        question="Q?",
        answer_markdown=answer,
        status=status,  # type: ignore[arg-type]
        citations=citations,
        gaps=gaps or [],
    )


def make_run() -> Run:
    verdicts = [
        {"claim": "c1", "supported": True, "reason": "ok"},
        {"claim": "c2", "supported": False, "reason": "no support"},
    ]
    steps = [
        Step(
            idx=0,
            kind="critique",
            agent="critic",
            output={"verdicts": verdicts[:1]},
            started_at=1.0,
            latency_ms=1.0,
        ),
        Step(
            idx=1,
            kind="critique",
            agent="critic",
            output={"verdicts": verdicts},
            started_at=2.0,
            latency_ms=1.0,
        ),
    ]
    return Run(
        run_id="r1",
        question="Q?",
        created_at="2026-11-19T10:00:00",
        config={"model": "m1", "provider": "openai_compat", "rrf_k": 60, "retrieval_k": 8},
        steps=steps,
        totals={
            "llm_calls": 9.0,
            "cached_calls": 2.0,
            "tool_calls": 6.0,
            "input_tokens": 100.0,
            "output_tokens": 20.0,
            "latency_ms": 2500.0,
        },
    )


DOCS = {KIRK.doc_id: KIRK, LOCAL.doc_id: LOCAL}


def save_run(runs_dir: Path, run_id: str = "r1") -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{run_id}.json").write_text(make_run().model_dump_json())
    (runs_dir / f"{run_id}.brief.json").write_text(make_brief().model_dump_json())
