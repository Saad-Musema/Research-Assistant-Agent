import sys
import webbrowser
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from research_agent.app import ask as run_ask
from research_agent.app import (
    build_services,
    fetch_arxiv_ids,
    library_counts,
    library_docs,
    load_run_bundle,
)
from research_agent.app import make_plan as run_make_plan
from research_agent.app import run_experiment as run_exp
from research_agent.config import get_settings
from research_agent.crew.messages import Brief
from research_agent.crew.plan_messages import DirectionStatus, ResearchPlan
from research_agent.eval.dataset import load_dataset
from research_agent.eval.novelty import (
    NoveltyReport,
    load_novelty_dataset,
    run_novelty_eval,
)
from research_agent.eval.novelty import report_path as novelty_report_path
from research_agent.eval.runner import EvalReport, report_path, run_eval
from research_agent.experiments.setup import setup_experiment_env
from research_agent.experiments.spec import ExperimentRecord
from research_agent.experiments.store import ExperimentStore
from research_agent.export import render_export
from research_agent.export.plan import plan_to_html, plan_to_markdown
from research_agent.ingest.ingestor import skip_reason
from research_agent.llm.base import ReplayMiss
from research_agent.llm.factory import make_llm
from research_agent.plans.store import UNSET, PlanStore, Unset
from research_agent.trace.html import render_run_html
from research_agent.trace.recorder import RunRecorder

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Research assistant crew.")
console = Console()
err = Console(stderr=True)

EMPTY_MSG = "Library is empty — run 'ra ingest <path>' or 'ra fetch-arxiv <id>' first."
REPLAY_MISS_MSG = "Not in the replay cache: rerun once with network to record it."
_BADGE = {"supported": "green", "partial": "yellow", "refused": "red"}


@app.command()
def ingest(paths: Annotated[list[Path], typer.Argument(help="Files or directories")]) -> None:
    """Add documents to the library."""
    services = build_services(get_settings())
    table = Table("file", "result", "reason")
    failed = False
    for path in paths:
        if not path.exists():
            table.add_row(str(path), "[red]skipped[/red]", "no such file or directory")
            failed = True
        elif path.is_dir():
            report = services.ingestor.ingest_dir(path)
            for doc_id in report.added:
                table.add_row(doc_id, "[green]added[/green]", "")
            for name, reason in report.skipped:
                table.add_row(name, "[yellow]skipped[/yellow]", reason)
        else:
            try:
                meta = services.ingestor.ingest_path(path)
            except Exception as e:  # noqa: BLE001 - report any bad file, do not traceback
                table.add_row(path.name, "[yellow]skipped[/yellow]", escape(skip_reason(e)))
            else:
                table.add_row(meta.doc_id, "[green]added[/green]", "")
    console.print(table)
    if failed:
        raise typer.Exit(1)


@app.command("fetch-arxiv")
def fetch_arxiv(ids: Annotated[list[str], typer.Argument(help="arXiv ids")]) -> None:
    """Download arXiv papers and add them to the library."""
    settings = get_settings()
    services = build_services(settings)
    report = fetch_arxiv_ids(settings, services, ids)
    table = Table("arxiv id", "result", "reason")
    for arxiv_id in report.added:
        table.add_row(arxiv_id, "[green]added[/green]", "")
    for arxiv_id, reason in report.skipped:
        table.add_row(arxiv_id, "[yellow]skipped[/yellow]", escape(reason))
    console.print(table)
    if report.skipped:
        raise typer.Exit(1)


def _render_brief(brief: Brief, trace_path: Path) -> None:
    console.print(Markdown(brief.answer_markdown))
    colour = _BADGE.get(brief.status, "white")
    console.print(f"\n[bold {colour}]\\[{brief.status}][/bold {colour}]")
    if brief.citations:
        table = Table("id", "title", "page", "source", title="Citations")
        for c in brief.citations:
            table.add_row(c.eid, c.title, "" if c.page is None else str(c.page), c.source)
        console.print(table)
    if brief.comparison:
        cmp = Table("paper", "method", "data", "result", "evidence", title="Comparison")
        for r in brief.comparison:
            cmp.add_row(r.paper, r.method, r.data, r.result, ", ".join(r.eids))
        console.print(cmp)
    if brief.gaps:
        console.print("[bold]Gaps[/bold]")
        for g in brief.gaps:
            console.print(f"  - {g}", highlight=False)
    if brief.unsupported_claims:
        console.print("[bold yellow]Flagged by critic[/bold yellow]")
        for claim in brief.unsupported_claims:
            console.print(f"  - {claim}", highlight=False)
    console.print(f"\nTrace: {trace_path}", highlight=False)


@app.command()
def ask(
    question: str,
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
    no_arxiv: Annotated[bool, typer.Option("--no-arxiv", help="Disable arXiv access")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print only the Brief JSON")] = False,
) -> None:
    """Ask a question over the library."""
    settings = get_settings()
    docs, _ = library_counts(settings)
    if docs == 0:
        err.print(EMPTY_MSG, highlight=False)
        raise typer.Exit(1)
    try:
        llm = make_llm(settings, replay)
    except ValueError as e:
        err.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from e
    services = build_services(settings)
    try:
        brief, trace_path = run_ask(
            settings, question, llm=llm, services=services, arxiv_enabled=not no_arxiv
        )
    except ReplayMiss as e:
        err.print(REPLAY_MISS_MSG, highlight=False)
        raise typer.Exit(3) from e
    if json_out:
        sys.stdout.write(brief.model_dump_json(indent=2) + "\n")
        return
    _render_brief(brief, trace_path)


def _render_eval(report: EvalReport) -> None:
    s = report.summary
    caption = (
        f"model={report.config.get('model')} · repeats={report.repeats} · n_items={report.n_items}"
    )
    table = Table("metric", "mean", "std", "n", title="Eval summary", caption=caption)
    for name in ("doc_recall", "citation_validity", "citation_precision", "refusal_correct"):
        m = s[name]
        table.add_row(name, f"{m['mean']:.3f}", f"{m['std']:.3f}", str(m["n"]))
    console.print(table)
    console.print(
        f"latency p50/p95: {s['latency_p50_ms']:.0f} / {s['latency_p95_ms']:.0f} ms · "
        f"tokens in/out: {s['mean_input_tokens']:.0f} / {s['mean_output_tokens']:.0f} · "
        f"errors: {s['errors']} · degraded: {s['degraded']} · "
        f"cached: {s['cached_fraction']:.0%}",
        highlight=False,
    )
    console.print(f"Report: {report_path(report)}", highlight=False)


@app.command("eval")
def eval_(
    dataset: Annotated[Path, typer.Argument(help="YAML eval dataset")],
    repeats: Annotated[int, typer.Option(min=1, help="Independent runs per item")] = 3,
    concurrency: Annotated[int, typer.Option(min=1, help="Parallel runs")] = 2,
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
    with_arxiv: Annotated[
        bool, typer.Option("--with-arxiv", help="Allow arXiv access during the eval")
    ] = False,
) -> None:
    """Run the eval dataset through the crew and report metrics."""
    settings = get_settings()
    try:
        items = load_dataset(dataset)
    except (OSError, ValueError) as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    docs, _ = library_counts(settings)
    if docs == 0:
        err.print(EMPTY_MSG, highlight=False)
        raise typer.Exit(1)
    services = build_services(settings)
    try:
        report = run_eval(
            items,
            settings,
            llm_factory=lambda r: make_llm(
                settings, replay=replay, salt="" if r == 0 else f"repeat-{r}"
            ),
            services=services,
            repeats=repeats,
            concurrency=concurrency,
            arxiv_enabled=with_arxiv,
            replay=replay,
            dataset=str(dataset),
        )
    except ValueError as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2) from e
    _render_eval(report)


def _render_novelty_eval(report: NoveltyReport) -> None:
    s = report.summary
    caption = f"model={s['model']} · n_items={s['n_items']} · llm_calls={s['llm_calls']}"
    table = Table("id", "expected", "got", "docs", "reason", title="Novelty eval", caption=caption)
    for r in report.per_item:
        colour = "green" if r.got == r.expected and not r.not_verified else "red"
        table.add_row(
            r.id,
            r.expected,
            f"[{colour}]{r.got}[/]",
            ", ".join(r.prior_work),
            escape(r.reason),
        )
    console.print(table)

    def pct(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.2f}"

    console.print(
        f"verdict_accuracy: {pct(s['verdict_accuracy'])} · "
        f"done_before_recall: {pct(s['done_before_recall'])} · "
        f"false_novel_rate: {pct(s['false_novel_rate'])} · "
        f"not_verified: {s['not_verified_count']}",
        highlight=False,
    )
    console.print(f"Report: {novelty_report_path(report)}", highlight=False)


@app.command("eval-novelty")
def eval_novelty(
    dataset: Annotated[Path, typer.Argument(help="YAML novelty dataset")],
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
    with_arxiv: Annotated[
        bool, typer.Option("--with-arxiv", help="Allow arXiv access during the eval")
    ] = False,
) -> None:
    """Check each idea of a dataset with the novelty critic and report accuracy."""
    settings = get_settings()
    try:
        items = load_novelty_dataset(dataset)
    except (OSError, ValueError) as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    docs, _ = library_counts(settings)
    if docs == 0:
        err.print(EMPTY_MSG, highlight=False)
        raise typer.Exit(1)
    try:
        llm = make_llm(settings, replay)
    except ValueError as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2) from e
    services = build_services(settings)
    try:
        report = run_novelty_eval(
            items,
            settings,
            llm=llm,
            services=services,
            arxiv_enabled=with_arxiv,
            replay=replay,
            dataset=str(dataset),
        )
    except ReplayMiss as e:
        err.print(REPLAY_MISS_MSG, highlight=False)
        raise typer.Exit(3) from e
    _render_novelty_eval(report)


@app.command()
def trace(
    run_id: str,
    open_: Annotated[bool, typer.Option("--open", help="Open in the browser")] = False,
) -> None:
    """Render a saved run as an HTML timeline."""
    settings = get_settings()
    src = settings.runs_dir / f"{run_id}.json"
    if not src.exists():
        err.print(f"[red]No such run: {run_id}[/red]")
        raise typer.Exit(1)
    out = settings.runs_dir / f"{run_id}.html"
    out.write_text(render_run_html(RunRecorder.load(src)), encoding="utf-8")
    console.print(str(out), highlight=False)
    if open_:
        webbrowser.open(out.resolve().as_uri())


class _Format(StrEnum):
    md = "md"
    bib = "bib"
    json = "json"
    html = "html"


@app.command()
def export(
    run_id: str,
    format_: Annotated[_Format, typer.Option("--format", help="Output format")] = _Format.md,
    out: Annotated[Path | None, typer.Option("--out", help="Write to a file")] = None,
) -> None:
    """Export a saved run as Markdown, BibTeX, JSON or a self-contained HTML page."""
    try:
        run, brief, docs = load_run_bundle(get_settings(), run_id)
    except FileNotFoundError as e:
        err.print(f"[red]No run {escape(run_id)}[/red]")
        raise typer.Exit(1) from e
    text = render_export(format_.value, brief, run, docs)
    if out is None:
        sys.stdout.write(text)
        return
    out.write_text(text, encoding="utf-8")
    console.print(str(out), highlight=False)


_NOVELTY_BADGE = {"novel": "green", "incremental": "yellow", "done_before": "red"}
_NOVELTY_LABEL = {
    "novel": "No closer prior work found in",
    "incremental": "Incremental",
    "done_before": "Done before",
}
_STATUS_COLOUR = {"approved": "green", "rejected": "red", "draft": "white"}


def _plan_store() -> PlanStore:
    plans_dir = get_settings().plans_dir
    assert plans_dir is not None
    return PlanStore(plans_dir)


def _load_plan(plan_id: str) -> ResearchPlan:
    plan = _plan_store().get(plan_id)
    if plan is None:
        err.print(f"[red]No plan {escape(plan_id)}[/red]")
        raise typer.Exit(1)
    return plan


def _render_plan(plan: ResearchPlan, path: Path | None = None) -> None:
    console.print(f"[bold]{escape(plan.goal)}[/bold]  ({plan.plan_id})")
    if plan.degraded_reason:
        console.print(f"[yellow]Degraded: {escape(plan.degraded_reason)}[/yellow]")
    for d in plan.directions:
        n = d.novelty
        badge = "not checked"
        colour = "white"
        if n is not None:
            if n.verified:
                colour = _NOVELTY_BADGE[n.verdict]
                badge = (
                    f"{_NOVELTY_LABEL['novel']} {n.scope}"
                    if n.verdict == "novel"
                    else f"{_NOVELTY_LABEL[n.verdict]} ({n.scope})"
                )
            else:
                colour = "white"
                badge = escape(f"Not verified: {n.why_unverified}")
        status = f"[{_STATUS_COLOUR[d.status]}]{d.status}[/]"
        console.print(
            f"\n{d.id}  [bold]{escape(d.title)}[/bold]  {status}  [{colour}]\\[{badge}][/]"
        )
        console.print(f"  {escape(d.summary)}", highlight=False)
        console.print(f"  Hypothesis: {escape(d.hypothesis)}", highlight=False)
        if d.note:
            console.print(f"  Note: {escape(d.note)}", highlight=False)
    if path is not None:
        console.print(f"\nPlan: {path}", highlight=False)


@app.command()
def plan(
    goal: str,
    from_run: Annotated[
        list[str] | None, typer.Option("--from-run", help="Reuse the evidence of a saved run")
    ] = None,
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
    no_arxiv: Annotated[bool, typer.Option("--no-arxiv", help="Disable arXiv access")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print only the plan JSON")] = False,
) -> None:
    """Propose research directions for a goal and check each one for novelty."""
    settings = get_settings()
    try:
        llm = make_llm(settings, replay)
    except ValueError as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2) from e
    services = build_services(settings)
    try:
        plan_, path = run_make_plan(
            settings,
            goal,
            llm=llm,
            services=services,
            arxiv_enabled=not no_arxiv,
            source_run_ids=from_run or [],
        )
    except ReplayMiss as e:
        err.print(REPLAY_MISS_MSG, highlight=False)
        raise typer.Exit(3) from e
    except ValueError as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    if json_out:
        sys.stdout.write(plan_.model_dump_json(indent=2) + "\n")
        return
    _render_plan(plan_, path)


@app.command()
def plans() -> None:
    """List saved research plans."""
    table = Table("plan", "goal", "created", "directions", "approved", "rejected")
    table.columns[0].no_wrap = True
    for p in _plan_store().list():
        table.add_row(
            p.plan_id,
            escape(p.goal),
            p.created_at,
            str(len(p.directions)),
            str(sum(1 for d in p.directions if d.status == "approved")),
            str(sum(1 for d in p.directions if d.status == "rejected")),
        )
    console.print(table)


@app.command("plan-show")
def plan_show(plan_id: str) -> None:
    """Show one research plan."""
    _render_plan(_load_plan(plan_id))


class _Decision(StrEnum):
    approved = "approved"
    rejected = "rejected"


@app.command("plan-set")
def plan_set(
    plan_id: str,
    direction_id: str,
    status: _Decision,
    note: Annotated[str | None, typer.Option("--note", help="Why")] = None,
    clear_note: Annotated[bool, typer.Option("--clear-note", help="Remove the note")] = False,
) -> None:
    """Approve or reject one direction of a plan; the note is kept unless changed."""
    if note is not None and clear_note:
        err.print("[red]Use either --note or --clear-note[/red]")
        raise typer.Exit(1)
    chosen: DirectionStatus = status.value
    new_note: str | None | Unset = None if clear_note else UNSET if note is None else note
    try:
        _plan_store().update_direction(plan_id, direction_id, chosen, new_note)
    except KeyError as e:
        err.print(f"[red]No plan or direction: {escape(plan_id)} {escape(direction_id)}[/red]")
        raise typer.Exit(1) from e
    console.print(f"{plan_id} {direction_id}: {chosen}", highlight=False)


class _PlanFormat(StrEnum):
    md = "md"
    html = "html"


@app.command("export-plan")
def export_plan(
    plan_id: str,
    format_: Annotated[
        _PlanFormat, typer.Option("--format", help="Output format")
    ] = _PlanFormat.md,
    out: Annotated[Path | None, typer.Option("--out", help="Write to a file")] = None,
) -> None:
    """Export a research plan as Markdown or a self-contained HTML page."""
    plan_ = _load_plan(plan_id)
    docs = library_docs(get_settings())
    text = plan_to_markdown(plan_, docs) if format_ is _PlanFormat.md else plan_to_html(plan_, docs)
    if out is None:
        sys.stdout.write(text)
        return
    out.write_text(text, encoding="utf-8")
    console.print(str(out), highlight=False)


def _dir_stats(path: Path | None) -> tuple[int, int]:
    if path is None or not path.exists():
        return 0, 0
    files = [p for p in path.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


@app.command("experiments-setup")
def experiments_setup(
    yes: Annotated[bool, typer.Option("--yes", help="Approve the MNIST download")] = False,
) -> None:
    """Create the experiment environment and fetch MNIST (asks before downloading)."""

    def approve(url: str, size: int) -> bool:
        return yes or typer.confirm(f"Download {url} ({size / 1e6:.1f} MB)?")

    try:
        env = setup_experiment_env(get_settings(), approve_download=approve)
    except (RuntimeError, ValueError) as exc:
        err.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"python: {env.python}\nlock: {env.lock_hash[:12]}\nmnist: {env.mnist}")


class _Backend(StrEnum):
    fabricpc = "fabricpc"
    torch = "torch"


_VERDICT_COLOUR = {"supported": "green", "refuted": "red", "inconclusive": "yellow"}


def _experiment_store() -> ExperimentStore:
    return ExperimentStore(get_settings().experiments_dir / "runs")


def _render_experiment(rec: ExperimentRecord) -> None:
    colour = _VERDICT_COLOUR.get(rec.verdict or "", "white")
    console.print(f"[bold]{rec.experiment_id}[/bold]  plan {rec.plan_id} / {rec.direction_id}")
    console.print(f"status: {rec.status}  verdict: [{colour}]{rec.verdict or '-'}[/]")
    if rec.reason:
        console.print(f"reason: {escape(rec.reason)}", highlight=False)
    spec = rec.spec
    console.print(
        f"{spec.backend} / {spec.benchmark} ({spec.n_tasks} tasks) · "
        f"primary {spec.primary_metric}, expected {spec.expected_direction}",
        highlight=False,
    )
    if rec.summary:
        table = Table("condition", "mean", "std", "n", "diff vs baseline", "clear")
        for c in rec.summary:
            diff = "" if c.diff_vs_baseline is None else f"{c.diff_vs_baseline:+.4f}"
            table.add_row(c.name, f"{c.mean:.4f}", f"{c.std:.4f}", str(c.n), diff, str(c.clear))
        console.print(table)
    if rec.verdict_text:
        console.print(escape(rec.verdict_text), highlight=False)


@app.command()
def experiment(
    plan_id: str,
    direction_id: str,
    backend: Annotated[
        _Backend | None, typer.Option("--backend", help="Force the learner backend")
    ] = None,
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print only the record JSON")] = False,
) -> None:
    """Run a small sandboxed experiment for an approved direction of a plan."""
    settings = get_settings()
    try:
        llm = make_llm(settings, replay)
    except ValueError as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2) from e
    services = build_services(settings)
    try:
        rec, path = run_exp(
            settings,
            plan_id,
            direction_id,
            llm=llm,
            services=services,
            backend=backend.value if backend else None,
        )
    except ReplayMiss as e:
        err.print(REPLAY_MISS_MSG, highlight=False)
        raise typer.Exit(3) from e
    except KeyError as e:
        err.print(f"[red]No plan or direction: {escape(plan_id)} {escape(direction_id)}[/red]")
        raise typer.Exit(1) from e
    except (ValueError, RuntimeError) as e:
        err.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    if json_out:
        sys.stdout.write(rec.model_dump_json(indent=2) + "\n")
        return
    _render_experiment(rec)
    console.print(f"\nTrace: {path}", highlight=False)


@app.command()
def experiments() -> None:
    """List saved experiments."""
    table = Table("experiment", "plan", "direction", "status", "verdict", "created")
    for col in table.columns[:1] + table.columns[3:5]:
        col.no_wrap = True
    for r in _experiment_store().list():
        table.add_row(
            r.experiment_id, r.plan_id, r.direction_id, r.status, r.verdict or "", r.created_at
        )
    console.print(table)


@app.command("experiment-show")
def experiment_show(experiment_id: str) -> None:
    """Show one experiment."""
    rec = _experiment_store().get(experiment_id)
    if rec is None:
        err.print(f"[red]No experiment {escape(experiment_id)}[/red]")
        raise typer.Exit(1)
    _render_experiment(rec)


@app.command()
def info() -> None:
    """Show library and configuration status."""
    settings = get_settings()
    docs, chunks = library_counts(settings)
    _, index_bytes = _dir_stats(settings.index_dir)
    cache_files, cache_bytes = _dir_stats(settings.cache_dir)
    console.print(f"docs: {docs}", highlight=False)
    console.print(f"chunks: {chunks}", highlight=False)
    console.print(f"index size: {index_bytes / 1024:.1f} KiB", highlight=False)
    console.print(f"provider: {settings.provider}", highlight=False)
    console.print(f"model: {settings.model or '(unset)'}", highlight=False)
    console.print(f"cache: {cache_files} entries, {cache_bytes / 1024:.1f} KiB", highlight=False)


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="Port to listen on")] = 8000,
    host: Annotated[str, typer.Option(help="Interface to bind")] = "127.0.0.1",
    replay: Annotated[bool, typer.Option(help="Serve LLM calls from the cache only")] = False,
) -> None:
    """Run the HTTP API for the web UI."""
    import uvicorn

    from research_agent.server.api import create_app

    uvicorn.run(create_app(get_settings(), replay=replay), host=host, port=port)


if __name__ == "__main__":
    app()
