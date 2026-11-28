import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from research_agent import app as app_module
from research_agent import cli
from research_agent.app import Services, build_services
from research_agent.arxiv_client import ArxivPaper, FakeArxivClient
from research_agent.config import Settings
from research_agent.crew.messages import Brief
from research_agent.experiments.sandbox import FakeLauncher
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.plans.store import PlanStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.trace.recorder import RunRecorder
from tests.experiments.test_runner import GOOD as GOOD_REGIONS
from tests.experiments.test_runner import _direction as exp_direction
from tests.experiments.test_runner import _full as exp_full
from tests.experiments.test_runner import _judge as exp_judge
from tests.experiments.test_runner import _llm as exp_llm
from tests.experiments.test_runner import _plan as exp_plan
from tests.experiments.test_runner import _smoke as exp_smoke
from tests.experiments.test_runner import _spec_dict as exp_spec_dict
from tests.export.conftest import save_run

runner = CliRunner()

PAPER = ArxivPaper("2401.00001", "Predictive Coding Survey", ("A. Author",), 2024, "abs", "u")
QUESTION = "What do Hopfield networks store?"


@pytest.fixture
def env(tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    arxiv = FakeArxivClient({"2401.00001": (PAPER, "Predictive coding minimises error. " * 5)})

    def fake_build(settings: Settings, embedder=None, arxiv_client=None) -> Services:  # type: ignore[no-untyped-def]
        return build_services(settings, embedder=HashEmbedder(), arxiv=arxiv)

    monkeypatch.setattr(cli, "get_settings", lambda: tmp_settings)
    monkeypatch.setattr(cli, "build_services", fake_build)
    return tmp_settings


def _write_doc(tmp_path: Path) -> Path:
    doc = tmp_path / "hopfield.txt"
    doc.write_text("Hopfield\n\nHopfield networks store patterns as attractors of an energy.")
    return doc


def _script() -> list:  # type: ignore[type-arg]
    plan = {"sub_questions": [{"id": "q1", "text": QUESTION, "route": "library"}]}
    draft = {
        "answer_markdown": "They store patterns [E1].",
        "claims": [{"text": "They store patterns.", "eids": ["E1"]}],
    }
    verdict = {"verdicts": [{"claim_index": 1, "supported": True, "reason": "r"}]}
    return [
        fake_text(json.dumps(plan)),
        fake_tool("search_library", query="hopfield patterns"),
        fake_text("found"),
        fake_text(json.dumps(draft)),
        fake_text(json.dumps(verdict)),
    ]


def test_ingest_then_info(env: Settings, tmp_path: Path) -> None:
    res = runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    assert res.exit_code == 0, res.output
    info = runner.invoke(cli.app, ["info"])
    assert info.exit_code == 0, info.output
    assert "docs: 1" in info.output


def test_ingest_dir_reports_skipped(env: Settings, tmp_path: Path) -> None:
    d = tmp_path / "lib"
    d.mkdir()
    (d / "a.txt").write_text("alpha\n\nsome text about alpha")
    (d / "b.xyz").write_text("nope")
    res = runner.invoke(cli.app, ["ingest", str(d)])
    assert res.exit_code == 0, res.output
    assert "a" in res.output and "b.xyz" in res.output


def test_ask_empty_library_exits_cleanly(env: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM([])
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: llm)
    res = runner.invoke(cli.app, ["ask", QUESTION])
    assert res.exit_code == 1
    assert "Library is empty" in res.output
    assert llm.calls == []


def test_ask_json_output_is_valid_brief(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    llm = FakeLLM(_script())
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: llm)
    res = runner.invoke(cli.app, ["ask", QUESTION, "--json", "--no-arxiv"])
    assert res.exit_code == 0, res.output
    brief = Brief.model_validate_json(res.stdout)
    assert brief.status == "supported"
    assert (env.runs_dir / f"{brief.run_id}.json").exists()
    assert (env.runs_dir / f"{brief.run_id}.brief.json").exists()
    trace = (env.runs_dir / f"{brief.run_id}.json").read_text()
    assert "api_key" not in trace


def test_ask_renders_answer_and_citations(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: FakeLLM(_script()))
    res = runner.invoke(cli.app, ["ask", QUESTION])
    assert res.exit_code == 0, res.output
    assert "supported" in res.output
    assert "E1" in res.output
    assert ".json" in res.output


def test_trace_writes_html(env: Settings) -> None:
    rec = RunRecorder("q", {})
    rec.record("final", "supervisor", None, {"status": "supported"})
    rec.save(env.runs_dir)
    res = runner.invoke(cli.app, ["trace", rec.run_id])
    assert res.exit_code == 0, res.output
    html = env.runs_dir / f"{rec.run_id}.html"
    assert html.exists() and "<html" in html.read_text().lower()


def test_trace_open_uses_browser(env: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = RunRecorder("q", {})
    rec.save(env.runs_dir)
    opened: list[str] = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    res = runner.invoke(cli.app, ["trace", rec.run_id, "--open"])
    assert res.exit_code == 0, res.output
    assert opened and opened[0].endswith(f"{rec.run_id}.html")


def test_trace_missing_run_exits_1(env: Settings) -> None:
    assert runner.invoke(cli.app, ["trace", "nope"]).exit_code == 1


def test_fetch_arxiv_ingests_and_reports(env: Settings) -> None:
    res = runner.invoke(cli.app, ["fetch-arxiv", "2401.00001", "9999.99999"])
    assert res.exit_code == 1
    assert "2401.00001" in res.output and "9999.99999" in res.output
    assert "docs: 1" in runner.invoke(cli.app, ["info"]).output


def test_eval_command_prints_table_with_caption_and_report(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    ds = tmp_path / "ds.yaml"
    ds.write_text(f"- {{id: a, question: '{QUESTION}', answerable: true}}\n")
    salts: list[str] = []

    def fake_make(s: Settings, replay: bool = False, salt: str = "") -> FakeLLM:
        salts.append(salt)
        return FakeLLM(_script())

    monkeypatch.setattr(cli, "make_llm", fake_make)
    res = runner.invoke(cli.app, ["eval", str(ds), "--repeats", "2", "--concurrency", "1"])
    assert res.exit_code == 0, res.output
    assert salts == ["", "repeat-1"]
    flat = " ".join(res.output.split())
    assert "repeats=2" in flat and "model=fake" in flat and "n_items=1" in flat
    assert "refusal_correct" in res.output
    assert list(env.runs_dir.glob("eval-*.json"))


def test_eval_command_bad_dataset_exits_1(env: Settings, tmp_path: Path) -> None:
    ds = tmp_path / "ds.yaml"
    ds.write_text(
        "- {id: a, question: q, answerable: true}\n- {id: a, question: r, answerable: true}\n"
    )
    res = runner.invoke(cli.app, ["eval", str(ds)])
    assert res.exit_code == 1 and "duplicate" in res.output


def test_ask_replay_miss_exits_3_without_key(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    offline = env.model_copy(update={"provider": "openai_compat", "model": "m", "api_key": None})
    monkeypatch.setattr(cli, "get_settings", lambda: offline)
    res = runner.invoke(cli.app, ["ask", QUESTION, "--replay", "--no-arxiv"])
    assert res.exit_code == 3, res.output
    assert "Not in the replay cache" in res.output
    assert "Traceback" not in res.output


def test_info_does_not_create_database(env: Settings) -> None:
    assert env.db_path is not None
    res = runner.invoke(cli.app, ["info"])
    assert res.exit_code == 0, res.output
    assert not env.db_path.exists()


def test_ingest_corrupt_pdf_is_reported_not_raised(env: Settings, tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    res = runner.invoke(cli.app, ["ingest", str(bad)])
    assert res.exit_code == 0, res.output
    assert "skipped" in res.output


def test_failed_run_keeps_partial_trace(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    offline = env.model_copy(update={"provider": "openai_compat", "model": "m"})
    monkeypatch.setattr(cli, "get_settings", lambda: offline)
    runner.invoke(cli.app, ["ask", QUESTION, "--replay", "--no-arxiv"])
    assert len(list(env.runs_dir.glob("*.json"))) == 1


def test_cli_export_formats(env: Settings, tmp_path: Path) -> None:
    save_run(env.runs_dir)
    expect = {"md": "# Q?", "bib": "@misc{", "json": '"references"', "html": "<!doctype html>"}
    for fmt, needle in expect.items():
        res = runner.invoke(cli.app, ["export", "r1", "--format", fmt])
        assert res.exit_code == 0, res.output
        assert needle in res.stdout
        out = tmp_path / f"out.{fmt}"
        res = runner.invoke(cli.app, ["export", "r1", "--format", fmt, "--out", str(out)])
        assert res.exit_code == 0, res.output
        assert needle in out.read_text(encoding="utf-8")
    assert runner.invoke(cli.app, ["export", "r1"]).stdout.startswith("# Q?")


def test_cli_export_unknown_run_exits_1(env: Settings) -> None:
    res = runner.invoke(cli.app, ["export", "nope"])
    assert res.exit_code == 1
    assert "No run nope" in res.output


def test_cli_export_bad_format_rejected(env: Settings) -> None:
    save_run(env.runs_dir)
    assert runner.invoke(cli.app, ["export", "r1", "--format", "pdf"]).exit_code != 0


def _make_plan_via_cli(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> str:
    from tests.crew.test_plan_crew import novelty_calls, proposals

    runner.invoke(cli.app, ["ingest", str(_write_doc(tmp_path))])
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: FakeLLM(_script()))
    brief = Brief.model_validate_json(
        runner.invoke(cli.app, ["ask", QUESTION, "--json", "--no-arxiv"]).stdout
    )
    script = [proposals(1, ["E1"]), *novelty_calls(1)]
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: FakeLLM(script))
    res = runner.invoke(
        cli.app,
        ["plan", "Improve Hopfield storage", "--from-run", brief.run_id, "--no-arxiv", *extra],
    )
    assert res.exit_code == 0, res.output
    return res.stdout


def test_cli_plan_from_run_prints_directions(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _make_plan_via_cli(env, tmp_path, monkeypatch)
    assert "t0" in out and "Not verified" in out
    files = list((env.runs_dir / "plans").glob("*.json"))
    assert len(files) == 1 and files[0].stem in out
    listing = runner.invoke(cli.app, ["plans"])
    assert listing.exit_code == 0 and files[0].stem in listing.output
    shown = runner.invoke(cli.app, ["plan-show", files[0].stem])
    assert shown.exit_code == 0 and "t0" in shown.output


def test_cli_plan_json_prints_plan(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research_agent.crew.plan_messages import ResearchPlan

    plan = ResearchPlan.model_validate_json(
        _make_plan_via_cli(env, tmp_path, monkeypatch, "--json")
    )
    assert plan.directions[0].title == "t0"


def test_cli_plan_unknown_run_exits_1(env: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: FakeLLM([]))
    res = runner.invoke(cli.app, ["plan", "g", "--from-run", "nope", "--no-arxiv"])
    assert res.exit_code == 1 and "No run nope" in res.output


def test_cli_plan_set_updates_status(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_plan_via_cli(env, tmp_path, monkeypatch)
    pid = next((env.runs_dir / "plans").glob("*.json")).stem
    res = runner.invoke(cli.app, ["plan-set", pid, "d1", "approved", "--note", "go"])
    assert res.exit_code == 0, res.output
    saved = json.loads((env.runs_dir / "plans" / f"{pid}.json").read_text())
    assert saved["directions"][0]["status"] == "approved"
    assert saved["directions"][0]["note"] == "go"
    assert runner.invoke(cli.app, ["plan-set", pid, "d1", "maybe"]).exit_code != 0
    assert runner.invoke(cli.app, ["plan-set", pid, "zz", "approved"]).exit_code == 1
    assert runner.invoke(cli.app, ["plan-set", "nope", "d1", "approved"]).exit_code == 1


def test_cli_export_plan(env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_plan_via_cli(env, tmp_path, monkeypatch)
    pid = next((env.runs_dir / "plans").glob("*.json")).stem
    md = runner.invoke(cli.app, ["export-plan", pid])
    assert md.exit_code == 0 and md.stdout.startswith("# Research plan")
    out = tmp_path / "plan.html"
    res = runner.invoke(cli.app, ["export-plan", pid, "--format", "html", "--out", str(out)])
    assert res.exit_code == 0 and "<!doctype html>" in out.read_text(encoding="utf-8")
    assert runner.invoke(cli.app, ["export-plan", "nope"]).exit_code == 1


def test_cli_render_plan_unverified_novelty_says_not_verified(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_plan_via_cli(env, tmp_path, monkeypatch)
    path = next((env.runs_dir / "plans").glob("*.json"))
    data = json.loads(path.read_text())
    data["directions"][0]["novelty"] = {
        "verdict": "incremental",
        "reason": "not verified: BudgetExceeded",
        "eids": [],
        "scope": "library",
        "verified": False,
    }
    path.write_text(json.dumps(data))
    out = runner.invoke(cli.app, ["plan-show", path.stem]).output
    assert "Not verified: BudgetExceeded" in out
    assert "Incremental" not in out


def test_cli_plan_set_keeps_note_and_clear_note_removes_it(
    env: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_plan_via_cli(env, tmp_path, monkeypatch)
    path = next((env.runs_dir / "plans").glob("*.json"))
    pid = path.stem

    def note() -> object:
        return json.loads(path.read_text())["directions"][0]["note"]

    runner.invoke(cli.app, ["plan-set", pid, "d1", "rejected", "--note", "why"])
    assert runner.invoke(cli.app, ["plan-set", pid, "d1", "approved"]).exit_code == 0
    assert note() == "why"
    both = ["plan-set", pid, "d1", "approved", "--note", "x", "--clear-note"]
    assert runner.invoke(cli.app, both).exit_code == 1
    assert (
        runner.invoke(cli.app, ["plan-set", pid, "d1", "approved", "--clear-note"]).exit_code == 0
    )
    assert note() is None


# --- experiments ---------------------------------------------------------------------------


def _exp_setup(env: Settings, monkeypatch: pytest.MonkeyPatch, status: str = "approved") -> None:
    assert env.plans_dir is not None
    PlanStore(env.plans_dir).save(exp_plan(exp_direction(status)))
    launcher = FakeLauncher({"smoke": exp_smoke(), "full": exp_full()})
    monkeypatch.setattr(app_module, "_real_launcher", lambda s: launcher)
    llm = exp_llm(exp_spec_dict(), GOOD_REGIONS, exp_judge())
    monkeypatch.setattr(cli, "make_llm", lambda s, replay=False: llm)


def test_cli_experiment_happy_path_with_fakes(
    env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _exp_setup(env, monkeypatch)
    res = runner.invoke(cli.app, ["experiment", "plan-1", "d1", "--backend", "torch"])
    assert res.exit_code == 0, res.output
    assert "supported" in res.output and "wide" in res.output
    listing = runner.invoke(cli.app, ["experiments"])
    assert listing.exit_code == 0 and "supported" in listing.output
    exp_id = next((env.experiments_dir / "runs").iterdir()).name
    show = runner.invoke(cli.app, ["experiment-show", exp_id])
    assert show.exit_code == 0 and "plain" in show.output and "supported" in show.output
    assert runner.invoke(cli.app, ["experiment-show", "exp-nope"]).exit_code == 1


def test_cli_experiment_json_prints_record(env: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _exp_setup(env, monkeypatch)
    res = runner.invoke(cli.app, ["experiment", "plan-1", "d1", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["plan_id"] == "plan-1"


def test_cli_experiment_rejects_unapproved_and_unknown(
    env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _exp_setup(env, monkeypatch, status="draft")
    assert runner.invoke(cli.app, ["experiment", "plan-1", "d1"]).exit_code == 1
    assert runner.invoke(cli.app, ["experiment", "nope", "d1"]).exit_code == 1
    assert runner.invoke(cli.app, ["experiment", "plan-1", "zz"]).exit_code == 1
    assert runner.invoke(cli.app, ["experiment", "plan-1", "d1", "--backend", "jax"]).exit_code == 2
    assert not (env.experiments_dir / "runs").exists()


def test_cli_experiments_setup_requires_approval(
    env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_env(d: Path) -> Path:
        raise AssertionError("environment created")

    monkeypatch.setattr("research_agent.experiments.setup._ensure_venv", no_env)
    assert env.mnist_path is not None
    res = runner.invoke(cli.app, ["experiments-setup"], input="n\n")
    assert res.exit_code == 1, res.output
    assert not env.mnist_path.exists()
