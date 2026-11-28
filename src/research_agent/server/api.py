import hashlib
import json
import re
import secrets
import threading
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sse_starlette.sse import EventSourceResponse

from research_agent.app import (
    Services,
    ask,
    build_services,
    check_source_runs,
    experiments_ready,
    fetch_arxiv_ids,
    library_counts,
    library_docs,
    load_run_bundle,
    make_plan,
    run_experiment,
)
from research_agent.config import Settings
from research_agent.crew.messages import Brief
from research_agent.crew.plan_messages import ResearchPlan
from research_agent.experiments.sandbox import Launcher
from research_agent.experiments.splice import region_bodies
from research_agent.experiments.store import ExperimentStore, new_experiment_id
from research_agent.export import MEDIA_TYPES, ExportFormat, render_export
from research_agent.export.plan import plan_to_html, plan_to_markdown
from research_agent.ingest.ingestor import IngestReport, skip_reason
from research_agent.llm.base import LLM, ReplayMiss
from research_agent.llm.factory import make_llm
from research_agent.plans.store import UNSET, PlanStore, new_plan_id
from research_agent.server.runs import RunHub
from research_agent.server.schemas import (
    ArxivRequest,
    AskRequest,
    AskResponse,
    DirectionPatch,
    EvalReportOut,
    ExperimentDetail,
    ExperimentRequest,
    ExperimentResponse,
    ExperimentSummary,
    Health,
    IngestReportOut,
    LibraryDoc,
    LibraryResponse,
    PlanRequest,
    PlanResponse,
    PlanSummary,
    RunDetail,
    RunSummary,
)
from research_agent.trace.recorder import Run, RunRecorder, Step

_UPLOAD_EXTS = {".pdf", ".txt", ".md", ".docx"}
_MAX_UPLOAD = 50 * 1024 * 1024
_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PING_S = 15
PlanExportFormat = Literal["md", "html"]
_LOG_TAIL_CHARS = 4000
REPLAY_MISS_MSG = "Not in the replay cache: rerun once with network to record it."


def _tail(path: Path, n: int) -> str:
    """Last n bytes of a file without reading the rest; the log is written by sandboxed code."""
    with path.open("rb") as f:
        f.seek(max(f.seek(0, 2) - n, 0))
        return f.read(n).decode("utf-8", errors="replace")


def _new_run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _report(r: IngestReport) -> IngestReportOut:
    return IngestReportOut(added=r.added, skipped=r.skipped)


def _read_capped(f: UploadFile) -> bytes | None:
    data = f.file.read(_MAX_UPLOAD + 1)
    return None if len(data) > _MAX_UPLOAD else data


def _ingest_upload(svc: Services, papers_dir: Path, f: UploadFile, report: IngestReport) -> None:
    """Ingest one uploaded file; never overwrites or deletes an existing library file."""
    label = f.filename or ""
    name = Path(label).name
    if not name or name.startswith("."):
        report.skipped.append((label, "invalid file name"))
        return
    path = Path(name)
    if path.suffix.lower() not in _UPLOAD_EXTS:
        report.skipped.append((name, f"unsupported file type: {path.suffix or name}"))
        return
    try:
        data = _read_capped(f)
    except Exception as e:  # noqa: BLE001
        report.skipped.append((name, f"{type(e).__name__}: {e}"))
        return
    if data is None:
        report.skipped.append((name, "file larger than 50 MB"))
        return
    dest = papers_dir / name
    if dest.exists() and dest.read_bytes() != data:
        sha = hashlib.sha256(data).hexdigest()[:8]
        dest = papers_dir / f"{path.stem}-{sha}{path.suffix}"
    created = not dest.exists()
    try:
        if created:
            dest.write_bytes(data)
        meta = svc.ingestor.ingest_path(dest)
    except Exception as e:  # noqa: BLE001 - a bad file must not fail the batch
        if created:
            dest.unlink(missing_ok=True)
        report.skipped.append((name, skip_reason(e)))
    else:
        report.added.append(meta.doc_id)


def create_app(
    settings: Settings,
    *,
    services: Services | None = None,
    llm_factory: Callable[[], LLM] | None = None,
    replay: bool = False,
    launcher: Launcher | None = None,
) -> FastAPI:
    app = FastAPI(title="Research crew API")
    app.add_middleware(
        CORSMiddleware,
        # Local demo only: any port on the loopback host, never remote origins.
        allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )
    hub = RunHub()
    active: dict[str, tuple[str, str]] = {}  # run_id -> (question, created_at)
    active_plans: dict[str, str] = {}  # run_id -> plan_id, for plan runs only
    active_experiments: dict[str, str] = {}  # run_id -> experiment_id
    plans = PlanStore(settings.plans_dir) if settings.plans_dir else None
    experiments = ExperimentStore(settings.experiments_dir / "runs")
    run_lock = threading.Lock()
    lib_lock = threading.Lock()
    svc_lock = threading.Lock()
    holder: dict[str, Services] = {} if services is None else {"s": services}
    make: Callable[[], LLM] = llm_factory or (lambda: make_llm(settings, replay=replay))

    def get_services() -> Services:
        with svc_lock:
            if "s" not in holder:
                holder["s"] = build_services(settings)
            return holder["s"]

    def run_path(run_id: str) -> Path:
        if not _ID_RE.match(run_id):
            raise HTTPException(404, "run not found")
        return settings.runs_dir / f"{run_id}.json"

    def read_brief(run_id: str) -> dict[str, Any] | None:
        p = settings.runs_dir / f"{run_id}.brief.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def active_kind(run_id: str) -> Literal["ask", "plan", "experiment"]:
        if run_id in active_plans:
            return "plan"
        return "experiment" if run_id in active_experiments else "ask"

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        docs, chunks = library_counts(settings)
        run_id = next(iter(active), None)
        return Health(
            provider=settings.provider,
            model=settings.model or "",
            docs=docs,
            chunks=chunks,
            replay=replay,
            active_run_id=run_id,
            active_kind=None if run_id is None else active_kind(run_id),
            active_plan_id=active_plans.get(run_id) if run_id else None,
            active_experiment_id=active_experiments.get(run_id) if run_id else None,
            experiments_ready=experiments_ready(settings),
        )

    def worker(run_id: str, req: AskRequest, llm: LLM, svc: Services) -> None:
        def on_step(step: Step) -> None:
            hub.push(run_id, "step", step.model_dump(mode="json"))

        try:
            brief, _ = ask(
                settings,
                req.question,
                llm=llm,
                services=svc,
                arxiv_enabled=req.arxiv_enabled,
                on_step=on_step,
                run_id=run_id,
            )
            hub.push(run_id, "brief", brief.model_dump(mode="json"))
        except ReplayMiss:
            hub.push(run_id, "error", {"message": REPLAY_MISS_MSG})
        except Exception as e:  # noqa: BLE001
            hub.push(run_id, "error", {"message": f"{type(e).__name__}: {e}"})
        finally:
            active.pop(run_id, None)
            run_lock.release()
            hub.push(run_id, "done", {})

    @app.post("/api/ask", status_code=202, response_model=AskResponse)
    def start_run(req: AskRequest) -> AskResponse:
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "a run is in progress")
        started = False
        try:
            docs, _ = library_counts(settings)
            if docs == 0:
                raise HTTPException(400, "Library is empty")
            try:
                llm = make()
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            svc = get_services()
            run_id = _new_run_id()
            hub.create(run_id)
            active[run_id] = (req.question, datetime.now().isoformat(timespec="seconds"))
            threading.Thread(
                target=worker, args=(run_id, req, llm, svc), daemon=True, name=f"run-{run_id}"
            ).start()
            started = True
            return AskResponse(run_id=run_id)
        finally:
            if not started:
                active.clear()
                run_lock.release()

    def plan_worker(run_id: str, plan_id: str, req: PlanRequest, llm: LLM, svc: Services) -> None:
        def on_step(step: Step) -> None:
            hub.push(run_id, "step", step.model_dump(mode="json"))

        try:
            plan, _ = make_plan(
                settings,
                req.goal,
                llm=llm,
                services=svc,
                arxiv_enabled=req.arxiv_enabled,
                source_run_ids=req.source_run_ids,
                on_step=on_step,
                run_id=run_id,
                plan_id=plan_id,
            )
            hub.push(run_id, "plan", stored_plan_output(plan.model_dump(mode="json")))
        except ReplayMiss:
            hub.push(run_id, "error", {"message": REPLAY_MISS_MSG})
        except Exception as e:  # noqa: BLE001
            hub.push(run_id, "error", {"message": f"{type(e).__name__}: {e}"})
        finally:
            active.pop(run_id, None)
            active_plans.pop(run_id, None)
            run_lock.release()
            hub.push(run_id, "done", {})

    @app.post("/api/plans", status_code=202, response_model=PlanResponse)
    def start_plan(req: PlanRequest) -> PlanResponse:
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "a run is in progress")
        started = False
        try:
            try:
                check_source_runs(settings, req.source_run_ids)
                llm = make()
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            svc = get_services()
            run_id, plan_id = _new_run_id(), new_plan_id()
            hub.create(run_id)
            active[run_id] = (req.goal, datetime.now().isoformat(timespec="seconds"))
            active_plans[run_id] = plan_id
            threading.Thread(
                target=plan_worker,
                args=(run_id, plan_id, req, llm, svc),
                daemon=True,
                name=f"plan-{run_id}",
            ).start()
            started = True
            return PlanResponse(run_id=run_id, plan_id=plan_id)
        finally:
            if not started:
                active.clear()
                active_plans.clear()
                run_lock.release()

    def experiment_worker(
        run_id: str,
        experiment_id: str,
        plan_id: str,
        direction_id: str,
        backend: str | None,
        llm: LLM,
        svc: Services,
    ) -> None:
        def on_step(step: Step) -> None:
            hub.push(run_id, "step", step.model_dump(mode="json"))

        try:
            record, _ = run_experiment(
                settings,
                plan_id,
                direction_id,
                llm=llm,
                services=svc,
                launcher=launcher,
                on_step=on_step,
                run_id=run_id,
                experiment_id=experiment_id,
                backend=backend,
            )
            hub.push(run_id, "experiment", record.model_dump(mode="json"))
        except ReplayMiss:
            hub.push(run_id, "error", {"message": REPLAY_MISS_MSG})
        except Exception as e:  # noqa: BLE001
            hub.push(run_id, "error", {"message": f"{type(e).__name__}: {e}"})
        finally:
            active.pop(run_id, None)
            active_experiments.pop(run_id, None)
            run_lock.release()
            hub.push(run_id, "done", {})

    @app.post(
        "/api/plans/{plan_id}/directions/{direction_id}/experiment",
        status_code=202,
        response_model=ExperimentResponse,
    )
    def start_experiment(
        plan_id: str, direction_id: str, req: ExperimentRequest
    ) -> ExperimentResponse:
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "a run is in progress")
        started = False
        try:
            direction = next(
                (d for d in get_plan(plan_id).directions if d.id == direction_id), None
            )
            if direction is None:
                raise HTTPException(404, "direction not found")
            if direction.status != "approved":
                raise HTTPException(400, f"direction is {direction.status}, not approved")
            if launcher is None and not experiments_ready(settings):
                raise HTTPException(400, "experiment environment not set up: run experiments-setup")
            try:
                llm = make()
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            svc = get_services()
            run_id, experiment_id = _new_run_id(), new_experiment_id()
            hub.create(run_id)
            active[run_id] = (direction.title, datetime.now().isoformat(timespec="seconds"))
            active_experiments[run_id] = experiment_id
            threading.Thread(
                target=experiment_worker,
                args=(run_id, experiment_id, plan_id, direction_id, req.backend, llm, svc),
                daemon=True,
                name=f"experiment-{run_id}",
            ).start()
            started = True
            return ExperimentResponse(run_id=run_id, experiment_id=experiment_id)
        finally:
            if not started:
                active.clear()
                active_experiments.clear()
                run_lock.release()

    @app.get("/api/experiments", response_model=list[ExperimentSummary])
    def list_experiments() -> list[ExperimentSummary]:
        return [
            ExperimentSummary(
                experiment_id=r.experiment_id,
                plan_id=r.plan_id,
                direction_id=r.direction_id,
                status=r.status,
                verdict=r.verdict,
                created_at=r.created_at,
            )
            for r in experiments.list()
        ]

    @app.get("/api/experiments/{experiment_id}", response_model=ExperimentDetail)
    def experiment_detail(experiment_id: str) -> ExperimentDetail:
        record = experiments.get(experiment_id)
        if record is None:
            raise HTTPException(404, "experiment not found")
        exp_dir = experiments.root / experiment_id
        learner = exp_dir / "learner.py"
        code = (
            region_bodies(learner.read_text(encoding="utf-8", errors="replace"))
            if learner.is_file()
            else {}
        )
        logs = "".join(_tail(p, _LOG_TAIL_CHARS) for p in sorted(exp_dir.glob("*.log")))
        return ExperimentDetail(
            **record.model_dump(), code=code, log_tail=logs[-_LOG_TAIL_CHARS:] or None
        )

    def get_plan(plan_id: str) -> ResearchPlan:
        plan = plans.get(plan_id) if plans else None
        if plan is None:
            raise HTTPException(404, "plan not found")
        return plan

    @app.get("/api/plans", response_model=list[PlanSummary])
    def list_plans() -> list[PlanSummary]:
        return [
            PlanSummary(
                plan_id=p.plan_id,
                goal=p.goal,
                created_at=p.created_at,
                n_directions=len(p.directions),
                approved=sum(1 for d in p.directions if d.status == "approved"),
                rejected=sum(1 for d in p.directions if d.status == "rejected"),
            )
            for p in (plans.list() if plans else [])
        ]

    @app.get("/api/plans/{plan_id}", response_model=ResearchPlan)
    def plan_detail(plan_id: str) -> ResearchPlan:
        return get_plan(plan_id)

    @app.patch("/api/plans/{plan_id}/directions/{direction_id}", response_model=ResearchPlan)
    def patch_direction(plan_id: str, direction_id: str, body: DirectionPatch) -> ResearchPlan:
        get_plan(plan_id)
        assert plans is not None
        note = body.note if "note" in body.model_fields_set else UNSET
        try:
            return plans.update_direction(plan_id, direction_id, body.status, note)
        except KeyError as e:
            raise HTTPException(404, "direction not found") from e

    @app.get("/api/plans/{plan_id}/export")
    def export_plan(plan_id: str, format: PlanExportFormat = "md") -> Response:
        plan = get_plan(plan_id)
        docs = library_docs(settings)
        text = plan_to_markdown(plan, docs) if format == "md" else plan_to_html(plan, docs)
        return Response(
            text,
            media_type=MEDIA_TYPES[format],
            headers={"Content-Disposition": f'attachment; filename="{plan_id}.{format}"'},
        )

    def stored_plan_output(output: Any) -> Any:
        """The saved plan (it may have been edited since the run) or, if gone, the trace copy."""
        plan_id = output.get("plan_id") if isinstance(output, dict) else None
        stored = plans.get(plan_id) if plans and isinstance(plan_id, str) else None
        return stored.model_dump(mode="json") if stored else output

    async def from_hub(run_id: str) -> AsyncIterator[dict[str, str]]:
        async for name, data in hub.subscribe(run_id):
            yield {"event": name, "data": json.dumps(data)}

    async def from_disk(run_id: str) -> AsyncIterator[dict[str, str]]:
        run = RunRecorder.load(run_path(run_id))
        for step in run.steps:
            yield {"event": "step", "data": json.dumps(step.model_dump(mode="json"))}
        brief = read_brief(run_id)
        if brief is not None:
            yield {"event": "brief", "data": json.dumps(brief)}
        final = next((s for s in reversed(run.steps) if s.kind == "final"), None)
        if run.config.get("kind") == "plan" and final is not None:
            yield {"event": "plan", "data": json.dumps(stored_plan_output(final.output))}
        if run.config.get("kind") == "experiment":
            record = next((r for r in experiments.list() if r.run_id == run_id), None)
            if record is not None:
                yield {"event": "experiment", "data": record.model_dump_json()}
        yield {"event": "done", "data": "{}"}

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str) -> EventSourceResponse:
        if hub.has(run_id):
            gen = from_hub(run_id)
        elif run_path(run_id).exists():
            gen = from_disk(run_id)
        else:
            raise HTTPException(404, "run not found")
        return EventSourceResponse(gen, ping=_PING_S)

    def run_kind(kind: object) -> Literal["ask", "plan", "experiment"]:
        return "plan" if kind == "plan" else "experiment" if kind == "experiment" else "ask"

    @app.get("/api/runs", response_model=list[RunSummary])
    def list_runs() -> list[RunSummary]:
        out: list[RunSummary] = []
        for p in settings.runs_dir.glob("*.json"):
            if p.name.endswith(".brief.json") or p.name.startswith("eval-"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if raw.get("config", {}).get("eval_item"):
                    continue
                brief = read_brief(p.stem)
                out.append(
                    RunSummary(
                        run_id=raw["run_id"],
                        question=raw["question"],
                        created_at=raw["created_at"],
                        status=brief["status"] if brief else None,
                        totals=raw.get("totals", {}),
                        kind=run_kind(raw.get("config", {}).get("kind")),
                    )
                )
            except (OSError, ValueError, KeyError):
                continue
        out.sort(key=lambda r: (r.created_at, r.run_id), reverse=True)
        return out

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    def run_detail(run_id: str) -> RunDetail:
        path = run_path(run_id)
        if run_id in active:
            question, created_at = active[run_id]
            steps = [Step.model_validate(d) for n, d in hub.snapshot(run_id) if n == "step"]
            run = Run(run_id=run_id, question=question, created_at=created_at, steps=steps)
            return RunDetail(run=run, brief=None, running=True)
        if not path.exists():
            raise HTTPException(404, "run not found")
        brief = read_brief(run_id)
        run = Run.model_validate_json(path.read_text(encoding="utf-8"))
        if run.config.get("kind") == "plan":
            for step in run.steps:
                if step.kind == "final":
                    step.output = stored_plan_output(step.output)
        return RunDetail(run=run, brief=None if brief is None else Brief.model_validate(brief))

    @app.get("/api/runs/{run_id}/export")
    def export_run(run_id: str, format: ExportFormat = "md") -> Response:
        try:
            run, brief, docs = load_run_bundle(settings, run_id)
        except FileNotFoundError as e:
            raise HTTPException(404, "run not found") from e
        return Response(
            render_export(format, brief, run, docs),
            media_type=MEDIA_TYPES[format],
            headers={"Content-Disposition": f'attachment; filename="{run_id}.{format}"'},
        )

    @app.get("/api/library", response_model=LibraryResponse)
    def library() -> LibraryResponse:
        svc = get_services()
        counts: dict[str, int] = {}
        for c in svc.store.all_chunks():
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return LibraryResponse(
            docs=[
                LibraryDoc(
                    doc_id=d.doc_id,
                    title=d.title,
                    origin=d.origin,
                    path=d.path,
                    authors=list(d.authors),
                    year=d.year,
                    n_chunks=counts.get(d.doc_id, 0),
                )
                for d in svc.store.list_docs()
            ]
        )

    @app.post("/api/library/upload", response_model=IngestReportOut)
    def upload(files: list[UploadFile] = File(...)) -> IngestReportOut:  # noqa: B008
        assert settings.papers_dir is not None
        svc = get_services()
        report = IngestReport()
        settings.papers_dir.mkdir(parents=True, exist_ok=True)
        with lib_lock:
            for f in files:
                _ingest_upload(svc, settings.papers_dir, f, report)
        return _report(report)

    @app.post("/api/library/arxiv", response_model=IngestReportOut)
    def add_arxiv(req: ArxivRequest) -> IngestReportOut:
        svc = get_services()
        with lib_lock:
            return _report(fetch_arxiv_ids(settings, svc, req.ids))

    @app.get("/api/eval/latest", response_model=EvalReportOut)
    def eval_latest() -> EvalReportOut:
        files = sorted(settings.runs_dir.glob("eval-*.json"), key=lambda p: p.name)
        if not files:
            raise HTTPException(404, "no eval report")
        return EvalReportOut.model_validate_json(files[-1].read_text(encoding="utf-8"))

    return app
