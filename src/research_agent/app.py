import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from research_agent.arxiv_client import ArxivAPIClient, ArxivClient
from research_agent.config import Settings
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.messages import Brief
from research_agent.crew.plan_crew import PlanCrew
from research_agent.crew.plan_messages import ResearchPlan
from research_agent.crew.supervisor import Crew
from research_agent.crew.tools import ToolContext, ToolRegistry, default_registry
from research_agent.experiments.runner import ExperimentRunner
from research_agent.experiments.sandbox import Launcher, SandboxExecLauncher
from research_agent.experiments.spec import ExperimentRecord
from research_agent.experiments.store import ExperimentStore
from research_agent.ingest.ingestor import Ingestor, IngestReport
from research_agent.ingest.store import ChunkStore
from research_agent.llm.base import LLM, ToolCall
from research_agent.plans.store import PlanStore
from research_agent.retrieval.embedders import Embedder, SentenceTransformerEmbedder
from research_agent.retrieval.retriever import HybridRetriever
from research_agent.trace.recorder import Run, RunRecorder, Step
from research_agent.types import DocMeta, Evidence

HARNESS_ROOT = Path(__file__).resolve().parents[2] / "experiments_harness" / "src"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class Services:
    store: ChunkStore
    retriever: HybridRetriever
    ingestor: Ingestor
    arxiv: ArxivClient
    registry: ToolRegistry
    settings: Settings


def build_services(
    settings: Settings, embedder: Embedder | None = None, arxiv: ArxivClient | None = None
) -> Services:
    assert settings.db_path is not None
    assert settings.index_dir is not None
    assert settings.papers_dir is not None
    assert settings.cache_dir is not None
    for d in (settings.data_dir, settings.index_dir, settings.papers_dir, settings.runs_dir):
        d.mkdir(parents=True, exist_ok=True)
    store = ChunkStore(settings.db_path)
    if embedder is None:
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
    retriever = HybridRetriever.open(store, embedder, settings.index_dir, settings.rrf_k)
    ingestor = Ingestor(store, retriever, settings.chunk_target_chars, settings.chunk_overlap_chars)
    return Services(
        store=store,
        retriever=retriever,
        ingestor=ingestor,
        arxiv=arxiv if arxiv is not None else ArxivAPIClient(),
        registry=default_registry(),
        settings=settings,
    )


def tool_context(
    settings: Settings, services: Services, ingest_budget: int, arxiv_enabled: bool = True
) -> ToolContext:
    assert settings.papers_dir is not None
    return ToolContext(
        store=services.store,
        retriever=services.retriever,
        evidence=EvidenceStore(),
        arxiv=services.arxiv,
        ingestor=services.ingestor,
        papers_dir=settings.papers_dir,
        retrieval_k=settings.retrieval_k,
        retrieval_max_per_doc=settings.retrieval_max_per_doc,
        ingest_budget=ingest_budget,
        arxiv_enabled=arxiv_enabled,
    )


def library_counts(settings: Settings) -> tuple[int, int]:
    """(docs, chunks) read from the store alone, without loading any model."""
    assert settings.db_path is not None
    if not settings.db_path.exists():
        return 0, 0
    store = ChunkStore(settings.db_path)
    try:
        return len(store.list_docs()), store.count_chunks()
    finally:
        store.close()


def ask(
    settings: Settings,
    question: str,
    *,
    llm: LLM,
    services: Services,
    arxiv_enabled: bool = True,
    on_step: Callable[[Step], None] | None = None,
    run_id: str | None = None,
    evidence_sink: list[Evidence] | None = None,
    tags: dict[str, str] | None = None,
) -> tuple[Brief, Path]:
    ctx = tool_context(settings, services, settings.scout_ingest_budget, arxiv_enabled)
    config = {**settings.model_dump(mode="json", exclude={"api_key"}), **(tags or {})}
    recorder = RunRecorder(question, config, run_id=run_id, on_step=on_step)
    try:
        brief = Crew(llm, services.registry, ctx, settings).run(question, recorder)
    except BaseException:
        recorder.save(settings.runs_dir)  # keep the partial trace of a failed run
        raise
    trace_path = recorder.save(settings.runs_dir)
    trace_path.with_name(f"{recorder.run_id}.brief.json").write_text(
        brief.model_dump_json(indent=2), encoding="utf-8"
    )
    if evidence_sink is not None:
        evidence_sink.extend(ctx.evidence.all())
    if ctx.ingested:
        services.retriever.save()
    return brief, trace_path


def load_run_bundle(settings: Settings, run_id: str) -> tuple[Run, Brief, dict[str, DocMeta]]:
    """A saved run, its brief and the library metadata; FileNotFoundError for an unknown run."""
    if not _RUN_ID_RE.match(run_id):
        raise FileNotFoundError(run_id)
    run_file = settings.runs_dir / f"{run_id}.json"
    brief_file = settings.runs_dir / f"{run_id}.brief.json"
    if not run_file.is_file() or not brief_file.is_file():
        raise FileNotFoundError(run_id)
    run = RunRecorder.load(run_file)
    brief = Brief.model_validate_json(brief_file.read_text(encoding="utf-8"))
    return run, brief, library_docs(settings)


def library_docs(settings: Settings) -> dict[str, DocMeta]:
    if settings.db_path is None or not settings.db_path.exists():
        return {}
    store = ChunkStore(settings.db_path)
    try:
        return {d.doc_id: d for d in store.list_docs()}
    finally:
        store.close()


def check_source_runs(settings: Settings, run_ids: Sequence[str]) -> None:
    """ValueError for the first run id that has no saved brief."""
    for rid in run_ids:
        _source_brief_path(settings, rid)


def make_plan(
    settings: Settings,
    goal: str,
    *,
    llm: LLM,
    services: Services,
    arxiv_enabled: bool = True,
    source_run_ids: Sequence[str] = (),
    on_step: Callable[[Step], None] | None = None,
    run_id: str | None = None,
    plan_id: str | None = None,
) -> tuple[ResearchPlan, Path]:
    briefs = [_load_source_brief(settings, rid) for rid in source_run_ids]
    ctx = tool_context(settings, services, settings.scout_ingest_budget, arxiv_enabled)
    config = {**settings.model_dump(mode="json", exclude={"api_key"}), "kind": "plan"}
    recorder = RunRecorder(goal, config, run_id=run_id, on_step=on_step)
    crew = PlanCrew(llm, services.registry, ctx, settings)
    try:
        plan = crew.run(goal, recorder, briefs, plan_id)
    except BaseException:
        recorder.save(settings.runs_dir)  # keep the partial trace of a failed run
        raise
    recorder.save(settings.runs_dir)
    if ctx.ingested:
        services.retriever.save()
    assert crew.plan_path is not None
    return plan, crew.plan_path


def run_experiment(
    settings: Settings,
    plan_id: str,
    direction_id: str,
    *,
    llm: LLM,
    services: Services,
    launcher: Launcher | None = None,
    on_step: Callable[[Step], None] | None = None,
    run_id: str | None = None,
    experiment_id: str | None = None,
    backend: str | None = None,
) -> tuple[ExperimentRecord, Path]:
    assert settings.plans_dir is not None
    plan_store = PlanStore(settings.plans_dir)
    plan = plan_store.get(plan_id)
    if plan is None:
        raise KeyError(plan_id)
    direction = next((d for d in plan.directions if d.id == direction_id), None)
    if direction is None:
        raise KeyError(direction_id)
    if direction.status != "approved":
        raise ValueError(f"direction {direction_id} is {direction.status}, not approved")
    if launcher is None:
        launcher = _real_launcher(settings)
    config = {**settings.model_dump(mode="json", exclude={"api_key"}), "kind": "experiment"}
    recorder = RunRecorder(direction.title, config, run_id=run_id, on_step=on_step)
    runner = ExperimentRunner(
        llm,
        launcher,
        ExperimentStore(settings.experiments_dir / "runs"),
        plan_store,
        services.ingestor,
        settings,
    )
    try:
        record = runner.run(plan, direction, recorder, experiment_id, backend)
    except BaseException:
        recorder.save(settings.runs_dir)  # keep the partial trace of a failed run
        raise
    path = recorder.save(settings.runs_dir)
    return record, path


def experiments_ready(settings: Settings) -> bool:
    mnist = settings.mnist_path
    python = settings.experiments_dir / ".venv" / "bin" / "python"
    return python.exists() and mnist is not None and mnist.exists()


def _real_launcher(settings: Settings) -> Launcher:
    python = settings.experiments_dir / ".venv" / "bin" / "python"
    mnist = settings.mnist_path
    if not experiments_ready(settings) or mnist is None:
        raise RuntimeError("experiment environment not set up")
    return SandboxExecLauncher(python, HARNESS_ROOT, mnist)


def _source_brief_path(settings: Settings, run_id: str) -> Path:
    path = settings.runs_dir / f"{run_id}.brief.json"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or not path.is_file():
        raise ValueError(f"No run {run_id}")
    return path


def _load_source_brief(settings: Settings, run_id: str) -> Brief:
    path = _source_brief_path(settings, run_id)
    return Brief.model_validate_json(path.read_text(encoding="utf-8"))


def fetch_arxiv_ids(settings: Settings, services: Services, ids: list[str]) -> IngestReport:
    """Download arXiv papers into the library through the ingest_arxiv tool."""
    ctx = tool_context(settings, services, ingest_budget=max(len(ids), 1))
    report = IngestReport()
    for n, arxiv_id in enumerate(ids):
        call = ToolCall(id=f"fetch_{n}", name="ingest_arxiv", arguments={"arxiv_id": arxiv_id})
        outcome = services.registry.call(call, ctx)
        if outcome.ok and arxiv_id in ctx.ingested:
            report.added.append(arxiv_id)
        else:
            report.skipped.append((arxiv_id, outcome.text))
    if ctx.ingested:
        services.retriever.save()
    return report
