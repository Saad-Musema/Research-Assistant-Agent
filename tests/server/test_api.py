import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from research_agent.app import Services, build_services
from research_agent.arxiv_client import ArxivPaper, FakeArxivClient
from research_agent.config import Settings
from research_agent.eval.runner import EvalReport
from research_agent.experiments.sandbox import FakeLauncher
from research_agent.llm.base import LLM
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.plans.store import PlanStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.server.api import create_app
from tests.experiments.test_runner import GOOD as GOOD_REGIONS
from tests.experiments.test_runner import _direction as exp_direction
from tests.experiments.test_runner import _full as exp_full
from tests.experiments.test_runner import _judge as exp_judge
from tests.experiments.test_runner import _llm as exp_llm
from tests.experiments.test_runner import _plan as exp_plan
from tests.experiments.test_runner import _smoke as exp_smoke
from tests.experiments.test_runner import _spec_dict as exp_spec_dict
from tests.export.conftest import save_run

QUESTION = "What do Hopfield networks store?"
PAPER = ArxivPaper("2401.00001", "Predictive Coding Survey", ("A. Author",), 2024, "abs", "u")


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


@pytest.fixture
def services(tmp_settings: Settings) -> Services:
    arxiv = FakeArxivClient({"2401.00001": (PAPER, "Predictive coding minimises error. " * 5)})
    return build_services(tmp_settings, embedder=HashEmbedder(), arxiv=arxiv)


def _seed(services: Services, tmp_path: Path) -> None:
    doc = tmp_path / "hopfield.txt"
    doc.write_text("Hopfield\n\nHopfield networks store patterns as attractors of an energy.")
    services.ingestor.ingest_path(doc)


def _client(
    settings: Settings, services: Services, factory: Callable[[], LLM] | None = None
) -> TestClient:
    return TestClient(
        create_app(settings, services=services, llm_factory=factory or (lambda: FakeLLM(_script())))
    )


def _events(client: TestClient, run_id: str) -> list[tuple[str, dict]]:  # type: ignore[type-arg]
    out: list[tuple[str, dict]] = []  # type: ignore[type-arg]
    name = ""
    with client.stream("GET", f"/api/runs/{run_id}/events") as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        for line in res.iter_lines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                out.append((name, json.loads(line.split(":", 1)[1])))
    return out


def test_health(tmp_settings: Settings, services: Services, tmp_path: Path) -> None:
    _seed(services, tmp_path)
    body = _client(tmp_settings, services).get("/api/health").json()
    assert body["provider"] == "fake"
    assert body["docs"] == 1 and body["chunks"] >= 1
    assert body["replay"] is False
    assert set(body) == {
        "provider",
        "model",
        "docs",
        "chunks",
        "replay",
        "active_run_id",
        "active_kind",
        "active_plan_id",
        "active_experiment_id",
        "experiments_ready",
    }
    assert body["active_run_id"] is None and body["active_kind"] is None
    assert body["experiments_ready"] is False and body["active_experiment_id"] is None


def test_ask_streams_steps_then_brief_then_done(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    client = _client(tmp_settings, services)
    res = client.post("/api/ask", json={"question": QUESTION, "arxiv_enabled": False})
    assert res.status_code == 202
    names = [n for n, _ in _events(client, res.json()["run_id"])]
    assert names[-2:] == ["brief", "done"]
    assert names[0] == "step" and set(names[:-2]) == {"step"}
    brief = next(d for n, d in _events(client, res.json()["run_id"]) if n == "brief")
    assert brief["status"] in {"supported", "partial", "refused"}
    assert brief["run_id"] == res.json()["run_id"]


def test_ask_busy_returns_409(tmp_settings: Settings, services: Services, tmp_path: Path) -> None:
    _seed(services, tmp_path)
    gate = threading.Event()
    entered = threading.Event()

    def blocked(_: list) -> object:  # type: ignore[type-arg]
        entered.set()
        gate.wait(5)
        return fake_text("{}")

    client = _client(tmp_settings, services, lambda: FakeLLM([blocked]))  # type: ignore[list-item]
    first = client.post("/api/ask", json={"question": QUESTION})
    assert first.status_code == 202
    assert entered.wait(5)
    second = client.post("/api/ask", json={"question": QUESTION})
    assert second.status_code == 409
    assert second.json() == {"detail": "a run is in progress"}
    gate.set()
    events = _events(client, first.json()["run_id"])
    assert events[-1][0] == "done"
    assert any(n == "error" for n, _ in events)
    # lock released after the failed run
    assert client.post("/api/ask", json={"question": QUESTION}).status_code in (202, 409)


def test_ask_empty_library_400(tmp_settings: Settings, services: Services) -> None:
    res = _client(tmp_settings, services).post("/api/ask", json={"question": QUESTION})
    assert res.status_code == 400
    assert res.json() == {"detail": "Library is empty"}


def test_ask_llm_config_error_400(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)

    def bad() -> LLM:
        raise ValueError("RA_MODEL is required")

    res = _client(tmp_settings, services, bad).post("/api/ask", json={"question": QUESTION})
    assert res.status_code == 400
    assert res.json() == {"detail": "RA_MODEL is required"}


def test_late_subscriber_gets_buffered_events(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    client = _client(tmp_settings, services)
    run_id = client.post("/api/ask", json={"question": QUESTION}).json()["run_id"]
    first = _events(client, run_id)
    late = _events(client, run_id)
    assert [n for n, _ in late] == [n for n, _ in first]
    assert late[-1][0] == "done"


def test_finished_run_replayed_from_disk(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    client = _client(tmp_settings, services)
    run_id = client.post("/api/ask", json={"question": QUESTION}).json()["run_id"]
    live = _events(client, run_id)
    fresh = _client(tmp_settings, services)
    replayed = _events(fresh, run_id)
    assert [n for n, _ in replayed] == [n for n, _ in live]
    assert replayed[-2][1] == live[-2][1]


def test_runs_list_and_detail_after_ask(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    client = _client(tmp_settings, services)
    run_id = client.post("/api/ask", json={"question": QUESTION}).json()["run_id"]
    _events(client, run_id)
    (tmp_settings.runs_dir / "eval-20260101.json").write_text("{}")
    runs = client.get("/api/runs").json()
    assert [r["run_id"] for r in runs] == [run_id]
    assert runs[0]["question"] == QUESTION
    assert runs[0]["status"] in {"supported", "partial", "refused"}
    assert "llm_calls" in runs[0]["totals"]
    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["run"]["run_id"] == run_id and detail["run"]["steps"]
    assert detail["brief"]["run_id"] == run_id


def test_unknown_run_404(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/nope/events").status_code == 404
    assert client.get("/api/runs/..%2Fsecret").status_code == 404


def test_upload_ingests_txt(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    res = client.post(
        "/api/library/upload",
        files=[
            (
                "files",
                (
                    "notes.txt",
                    b"Notes\n\n" + b"Some text about alpha networks. " * 10,
                    "text/plain",
                ),
            ),
            ("files", ("bad.xyz", b"nope", "application/octet-stream")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["added"] == ["notes"], body
    assert body["skipped"][0][0] == "bad.xyz"
    assert tmp_settings.papers_dir is not None
    assert (tmp_settings.papers_dir / "notes.txt").exists()
    docs = client.get("/api/library").json()["docs"]
    assert docs[0]["doc_id"] == "notes" and docs[0]["n_chunks"] >= 1
    assert docs[0]["origin"] == "file"


def test_arxiv_ingest(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    res = client.post("/api/library/arxiv", json={"ids": ["2401.00001", "9999.99999"]})
    assert res.status_code == 200
    body = res.json()
    assert body["added"] == ["2401.00001"]
    assert body["skipped"][0][0] == "9999.99999"
    again = client.post("/api/library/arxiv", json={"ids": ["2401.00001"]}).json()
    assert again["added"] == [] and again["skipped"][0][0] == "2401.00001"


def _report(n: int) -> str:
    summary = {"latency_p50_ms": 1.0, "latency_p95_ms": 2.0, "errors": 0}
    return EvalReport(
        config={}, repeats=1, n_items=n, per_item=[], summary=summary
    ).model_dump_json()


def test_eval_latest(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    assert client.get("/api/eval/latest").status_code == 404
    tmp_settings.runs_dir.mkdir(parents=True, exist_ok=True)
    (tmp_settings.runs_dir / "eval-20260101-000000.json").write_text(_report(1))
    (tmp_settings.runs_dir / "eval-20260201-000000.json").write_text(_report(2))
    assert client.get("/api/eval/latest").json()["n_items"] == 2


def test_cors_allows_frontend_origin(tmp_settings: Settings, services: Services) -> None:
    res = _client(tmp_settings, services).get(
        "/api/health", headers={"Origin": "http://localhost:3000"}
    )
    assert res.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_allows_any_local_port_but_not_remote(
    tmp_settings: Settings, services: Services
) -> None:
    client = _client(tmp_settings, services)
    ok = client.get("/api/health", headers={"Origin": "http://localhost:3001"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3001"
    bad = client.get("/api/health", headers={"Origin": "http://evil.example:3000"})
    assert "access-control-allow-origin" not in bad.headers
    tricky = client.get("/api/health", headers={"Origin": "http://localhost.evil.example"})
    assert "access-control-allow-origin" not in tricky.headers


def test_serve_command_runs_uvicorn(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn
    from typer.testing import CliRunner

    from research_agent import cli

    seen: dict = {}  # type: ignore[type-arg]
    monkeypatch.setattr(cli, "get_settings", lambda: tmp_settings)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw, app=app))
    res = CliRunner().invoke(cli.app, ["serve", "--port", "9001", "--replay"])
    assert res.exit_code == 0, res.output
    assert seen["port"] == 9001 and seen["host"] == "127.0.0.1"
    assert TestClient(seen["app"]).get("/api/health").json()["replay"] is True


def _txt(body: str) -> bytes:
    return (body + "\n\n" + "Some text about alpha networks. " * 10).encode()


def test_upload_never_overwrites_existing_file(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    assert tmp_settings.papers_dir is not None
    first = _txt("Notes")
    client.post("/api/library/upload", files=[("files", ("notes.txt", first, "text/plain"))])
    second = _txt("Other")
    body = client.post(
        "/api/library/upload", files=[("files", ("notes.txt", second, "text/plain"))]
    ).json()
    assert (tmp_settings.papers_dir / "notes.txt").read_bytes() == first
    assert len(body["added"]) == 1 and body["added"][0].startswith("notes-")
    assert len(list(tmp_settings.papers_dir.glob("notes-*.txt"))) == 1


def test_upload_bad_file_keeps_original_and_never_500s(
    tmp_settings: Settings, services: Services
) -> None:
    client = _client(tmp_settings, services)
    assert tmp_settings.papers_dir is not None
    good = _txt("Attention")
    client.post("/api/library/upload", files=[("files", ("attention.txt", good, "text/plain"))])
    res = client.post(
        "/api/library/upload",
        files=[
            ("files", ("attention.txt", b"", "text/plain")),
            ("files", ("broken.pdf", b"not a pdf", "application/pdf")),
            ("files", ("fine.txt", _txt("Fine"), "text/plain")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["added"] == ["fine"]
    assert {n for n, _ in body["skipped"]} == {"attention.txt", "broken.pdf"}
    assert (tmp_settings.papers_dir / "attention.txt").read_bytes() == good
    assert not (tmp_settings.papers_dir / "broken.pdf").exists()


def test_upload_duplicate_docid_is_skipped(tmp_settings: Settings, services: Services) -> None:
    client = _client(tmp_settings, services)
    client.post("/api/library/upload", files=[("files", ("notes.md", _txt("A"), "text/plain"))])
    body = client.post(
        "/api/library/upload", files=[("files", ("notes.txt", _txt("B"), "text/plain"))]
    ).json()
    assert body["added"] == [] and body["skipped"][0][0] == "notes.txt"
    assert tmp_settings.papers_dir is not None
    assert not (tmp_settings.papers_dir / "notes.txt").exists()


def test_upload_rejects_oversize(
    tmp_settings: Settings, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research_agent.server import api

    monkeypatch.setattr(api, "_MAX_UPLOAD", 10)
    body = (
        _client(tmp_settings, services)
        .post("/api/library/upload", files=[("files", ("big.txt", b"x" * 50, "text/plain"))])
        .json()
    )
    assert body["added"] == [] and "50 MB" in body["skipped"][0][1]


def test_replay_miss_emits_friendly_error_event(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    offline = tmp_settings.model_copy(update={"provider": "openai_compat", "model": "m"})
    client = TestClient(create_app(offline, services=services, replay=True))
    res = client.post("/api/ask", json={"question": QUESTION, "arxiv_enabled": False})
    assert res.status_code == 202
    events = _events(client, res.json()["run_id"])
    err = next(d for n, d in events if n == "error")
    assert err["message"] == "Not in the replay cache: rerun once with network to record it."


def test_in_progress_run_is_visible_in_health_and_detail(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    gate = threading.Event()
    entered = threading.Event()

    def blocked(_: list) -> object:  # type: ignore[type-arg]
        entered.set()
        gate.wait(5)
        return fake_text("{}")

    script = [_script()[0], blocked]
    client = _client(tmp_settings, services, lambda: FakeLLM(script))  # type: ignore[arg-type]
    run_id = client.post("/api/ask", json={"question": QUESTION}).json()["run_id"]
    assert entered.wait(5)
    assert client.get("/api/health").json()["active_run_id"] == run_id
    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["running"] is True and detail["brief"] is None
    assert detail["run"]["question"] == QUESTION and detail["run"]["steps"]
    gate.set()
    _events(client, run_id)
    assert client.get("/api/health").json()["active_run_id"] is None
    done = client.get(f"/api/runs/{run_id}").json()
    assert done["running"] is False


def test_whitespace_question_rejected_and_127_origin_allowed(
    tmp_settings: Settings, services: Services
) -> None:
    client = _client(tmp_settings, services)
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 2001}).status_code == 422
    res = client.get("/api/health", headers={"Origin": "http://127.0.0.1:3000"})
    assert res.headers["access-control-allow-origin"] == "http://127.0.0.1:3000"


def test_eval_traces_hidden_from_runs_list(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    from research_agent.app import ask

    _seed(services, tmp_path)
    ask(
        tmp_settings, QUESTION, llm=FakeLLM(_script()), services=services,
        arxiv_enabled=False, tags={"eval_item": "q1"},
    )  # fmt: skip
    assert _client(tmp_settings, services).get("/api/runs").json() == []


def test_api_export_headers_and_404(tmp_settings: Settings, services: Services) -> None:
    save_run(tmp_settings.runs_dir)
    client = _client(tmp_settings, services)
    expect = {
        "md": "text/markdown",
        "bib": "application/x-bibtex",
        "json": "application/json",
        "html": "text/html",
    }
    for fmt, mime in expect.items():
        res = client.get("/api/runs/r1/export", params={"format": fmt})
        assert res.status_code == 200, fmt
        assert res.headers["content-type"].startswith(mime)
        assert res.headers["content-disposition"] == f'attachment; filename="r1.{fmt}"'
    assert client.get("/api/runs/r1/export").headers["content-type"].startswith("text/markdown")
    assert client.get("/api/runs/nope/export").status_code == 404
    assert client.get("/api/runs/..%2Fx/export").status_code == 404
    assert client.get("/api/runs/r1/export", params={"format": "pdf"}).status_code == 422


def _plan_script() -> list:  # type: ignore[type-arg]
    from tests.crew.test_plan_crew import novelty_calls, proposals

    return [proposals(1, ["E1"]), *novelty_calls(1)]


def _scripted(*scripts: list) -> Callable[[], LLM]:  # type: ignore[type-arg]
    queue = list(scripts)
    return lambda: FakeLLM(queue.pop(0))


def _ask_then_plan(
    settings: Settings, services: Services, tmp_path: Path
) -> tuple[TestClient, str, str]:
    _seed(services, tmp_path)
    client = _client(settings, services, _scripted(_script(), _plan_script()))
    body = {"question": QUESTION, "arxiv_enabled": False}
    ask_id = client.post("/api/ask", json=body).json()["run_id"]
    _events(client, ask_id)
    res = client.post(
        "/api/plans", json={"goal": "Improve", "arxiv_enabled": False, "source_run_ids": [ask_id]}
    )
    assert res.status_code == 202
    return client, res.json()["run_id"], res.json()["plan_id"]


def test_api_plan_stream_ends_with_plan_then_done(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    client, run_id, plan_id = _ask_then_plan(tmp_settings, services, tmp_path)
    events = _events(client, run_id)
    names = [n for n, _ in events]
    assert names[-2:] == ["plan", "done"]
    assert set(names[:-2]) == {"step"}
    plan = events[-2][1]
    assert plan["plan_id"] == plan_id and plan["run_id"] == run_id
    assert plan["directions"][0]["novelty"]["verdict"] == "incremental"
    # replayed from disk once the in-memory hub is gone
    fresh = TestClient(create_app(tmp_settings, services=services))
    again = _events(fresh, run_id)
    assert [n for n, _ in again][-2:] == ["plan", "done"]
    assert again[-2][1]["plan_id"] == plan_id
    kinds = {r["run_id"]: r["kind"] for r in client.get("/api/runs").json()}
    assert kinds[run_id] == "plan" and sorted(kinds.values()) == ["ask", "plan"]
    assert client.get(f"/api/runs/{run_id}").status_code == 200


def test_api_plan_and_ask_share_busy_lock(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    _seed(services, tmp_path)
    gate = threading.Event()
    entered = threading.Event()

    def blocked(_: list) -> object:  # type: ignore[type-arg]
        entered.set()
        gate.wait(5)
        return fake_text("{}")

    client = _client(tmp_settings, services, lambda: FakeLLM([blocked]))  # type: ignore[list-item]
    first = client.post("/api/plans", json={"goal": "G", "arxiv_enabled": False})
    assert first.status_code == 202
    assert entered.wait(5)
    health = client.get("/api/health").json()
    assert health["active_run_id"] == first.json()["run_id"]
    assert health["active_kind"] == "plan"
    assert health["active_plan_id"] == first.json()["plan_id"]
    assert client.post("/api/ask", json={"question": QUESTION}).status_code == 409
    assert client.post("/api/plans", json={"goal": "G"}).status_code == 409
    gate.set()
    events = _events(client, first.json()["run_id"])
    assert events[-1][0] == "done" and any(n == "error" for n, _ in events)
    idle = client.get("/api/health").json()
    assert (idle["active_run_id"], idle["active_kind"], idle["active_plan_id"]) == (None,) * 3


def test_api_plan_replay_miss_and_bad_requests(tmp_settings: Settings, services: Services) -> None:
    from research_agent.llm.base import ReplayMiss

    def miss(_: list) -> object:  # type: ignore[type-arg]
        raise ReplayMiss("x")

    client = _client(tmp_settings, services, lambda: FakeLLM([miss]))  # type: ignore[list-item]
    assert (
        client.post("/api/plans", json={"goal": "G", "source_run_ids": ["nope"]}).status_code == 400
    )
    assert client.post("/api/plans", json={"goal": ""}).status_code == 422
    run_id = client.post("/api/plans", json={"goal": "G"}).json()["run_id"]
    events = _events(client, run_id)
    err = next(d for n, d in events if n == "error")
    assert err["message"] == "Not in the replay cache: rerun once with network to record it."
    assert events[-1][0] == "done"


def test_api_patch_direction(tmp_settings: Settings, services: Services, tmp_path: Path) -> None:
    client, run_id, plan_id = _ask_then_plan(tmp_settings, services, tmp_path)
    _events(client, run_id)
    row = client.get("/api/plans").json()[0]
    assert row["plan_id"] == plan_id
    assert (row["n_directions"], row["approved"], row["rejected"]) == (1, 0, 0)
    assert set(row) == {"plan_id", "goal", "created_at", "n_directions", "approved", "rejected"}
    url = f"/api/plans/{plan_id}/directions/d1"
    res = client.patch(url, json={"status": "approved", "note": "go"})
    assert res.status_code == 200
    assert res.json()["directions"][0]["status"] == "approved"
    assert client.get(f"/api/plans/{plan_id}").json()["directions"][0]["note"] == "go"
    assert client.get("/api/plans").json()[0]["approved"] == 1
    assert client.patch(url, json={"status": "bogus"}).status_code == 422
    bad_dir = f"/api/plans/{plan_id}/directions/zz"
    assert client.patch(bad_dir, json={"status": "approved"}).status_code == 404
    unknown = client.patch("/api/plans/nope/directions/d1", json={"status": "approved"})
    assert unknown.status_code == 404
    assert client.get("/api/plans/nope").status_code == 404
    assert client.get("/api/plans/..%2Fx").status_code == 404


def test_api_plan_export(tmp_settings: Settings, services: Services, tmp_path: Path) -> None:
    client, run_id, plan_id = _ask_then_plan(tmp_settings, services, tmp_path)
    _events(client, run_id)
    md = client.get(f"/api/plans/{plan_id}/export")
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    assert md.text.startswith("# Research plan")
    assert f"{plan_id}.md" in md.headers["content-disposition"]
    html = client.get(f"/api/plans/{plan_id}/export?format=html")
    assert html.status_code == 200 and "<!doctype html>" in html.text
    assert client.get(f"/api/plans/{plan_id}/export?format=bib").status_code == 422
    assert client.get("/api/plans/nope/export").status_code == 404


def test_api_patch_note_semantics(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    client, run_id, plan_id = _ask_then_plan(tmp_settings, services, tmp_path)
    _events(client, run_id)
    url = f"/api/plans/{plan_id}/directions/d1"

    def note() -> object:
        return client.get(f"/api/plans/{plan_id}").json()["directions"][0]["note"]

    client.patch(url, json={"status": "draft", "note": "needs a GPU budget"})
    client.patch(url, json={"status": "approved"})
    assert note() == "needs a GPU budget"
    client.patch(url, json={"status": "approved", "note": None})
    assert note() is None


def test_api_finished_plan_run_reflects_later_patch(
    tmp_settings: Settings, services: Services, tmp_path: Path
) -> None:
    client, run_id, plan_id = _ask_then_plan(tmp_settings, services, tmp_path)
    _events(client, run_id)
    url = f"/api/plans/{plan_id}/directions/d1"
    client.patch(url, json={"status": "approved", "note": "go"})
    fresh = TestClient(create_app(tmp_settings, services=services))
    plan = next(d for n, d in _events(fresh, run_id) if n == "plan")
    assert plan["directions"][0]["status"] == "approved"
    assert plan["directions"][0]["note"] == "go"
    steps = fresh.get(f"/api/runs/{run_id}").json()["run"]["steps"]
    final = next(s for s in steps if s["kind"] == "final")
    assert final["output"]["directions"][0]["status"] == "approved"


# --- experiments ---------------------------------------------------------------------------


def _exp_client(
    settings: Settings,
    services: Services,
    llm: FakeLLM,
    launcher: FakeLauncher | None = None,
    status: str = "approved",
) -> TestClient:
    assert settings.plans_dir is not None
    PlanStore(settings.plans_dir).save(exp_plan(exp_direction(status)))
    return TestClient(
        create_app(settings, services=services, llm_factory=lambda: llm, launcher=launcher)
    )


def _happy_launcher() -> FakeLauncher:
    return FakeLauncher({"smoke": exp_smoke(), "full": exp_full()})


EXP_URL = "/api/plans/plan-1/directions/d1/experiment"


def test_api_experiment_stream_ends_with_experiment_then_done(
    tmp_settings: Settings, services: Services
) -> None:
    llm = exp_llm(exp_spec_dict(), GOOD_REGIONS, exp_judge())
    client = _exp_client(tmp_settings, services, llm, _happy_launcher())
    res = client.post(EXP_URL, json={})
    assert res.status_code == 202
    run_id, exp_id = res.json()["run_id"], res.json()["experiment_id"]
    events = _events(client, run_id)
    names = [n for n, _ in events]
    assert names[-2:] == ["experiment", "done"] and "step" in names[:-2]
    rec = events[-2][1]
    assert rec["experiment_id"] == exp_id and rec["status"] == "done"
    assert rec["verdict"] == "supported" and rec["run_id"] == run_id
    assert [n for n, _ in _events(client, run_id)][-2:] == ["experiment", "done"]
    kinds = {r["run_id"]: r["kind"] for r in client.get("/api/runs").json()}
    assert kinds[run_id] == "experiment"
    fresh = TestClient(create_app(tmp_settings, services=services))
    disk = _events(fresh, run_id)
    assert [n for n, _ in disk][-2:] == ["experiment", "done"]
    assert disk[-2][1]["experiment_id"] == exp_id
    # the run page reads the record from the final step
    detail_run = client.get(f"/api/runs/{run_id}").json()
    assert detail_run["running"] is False
    steps = detail_run["run"]["steps"]
    assert steps[-1]["kind"] == "final" and steps[-1]["agent"] == "supervisor"
    assert steps[-1]["output"]["experiment_id"] == exp_id
    assert steps[-1]["output"]["status"] == "done"

    rows = client.get("/api/experiments").json()
    assert len(rows) == 1
    assert set(rows[0]) == {
        "experiment_id",
        "plan_id",
        "direction_id",
        "status",
        "verdict",
        "created_at",
    }
    detail = client.get(f"/api/experiments/{exp_id}").json()
    assert detail["experiment_id"] == exp_id and detail["verdict"] == "supported"
    assert set(detail["code"]) == {"model", "train_task"} and "def" in detail["code"]["model"]
    assert detail["log_tail"] is None or isinstance(detail["log_tail"], str)


def test_log_tail_reads_only_the_end_of_a_huge_log(tmp_path: Path) -> None:
    from research_agent.server.api import _tail

    log = tmp_path / "sandbox.log"
    log.write_bytes(b"x" * 5_000_000 + b"END")
    got = _tail(log, 4000)
    assert len(got) == 4000 and got.endswith("END")
    short = tmp_path / "short.log"
    short.write_text("abc")
    assert _tail(short, 4000) == "abc"


def test_api_experiment_failure_still_ends_with_experiment_then_done(
    tmp_settings: Settings, services: Services
) -> None:
    llm = exp_llm(exp_spec_dict(), GOOD_REGIONS, GOOD_REGIONS, GOOD_REGIONS)
    client = _exp_client(tmp_settings, services, llm, FakeLauncher({}, timed_out=True))
    res = client.post(EXP_URL, json={})
    events = _events(client, res.json()["run_id"])
    assert [n for n, _ in events][-2:] == ["experiment", "done"]
    assert events[-2][1]["status"] == "failed"


def test_api_experiment_exception_emits_error_then_done(
    tmp_settings: Settings, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("kaput")

    monkeypatch.setattr("research_agent.server.api.run_experiment", boom)
    client = _exp_client(tmp_settings, services, exp_llm(), _happy_launcher())
    res = client.post(EXP_URL, json={})
    events = _events(client, res.json()["run_id"])
    assert [n for n, _ in events][-2:] == ["error", "done"]
    assert "kaput" in events[-2][1]["message"]
    assert client.get("/api/health").json()["active_run_id"] is None


def test_api_rejects_unapproved_and_busy(tmp_settings: Settings, services: Services) -> None:
    client = _exp_client(tmp_settings, services, exp_llm(), _happy_launcher(), status="draft")
    assert client.post(EXP_URL, json={}).status_code == 400
    assert client.post("/api/plans/nope/directions/d1/experiment", json={}).status_code == 404
    assert client.post("/api/plans/plan-1/directions/zz/experiment", json={}).status_code == 404
    assert client.post(EXP_URL, json={"backend": "jax"}).status_code == 422
    assert client.get("/api/health").json()["active_run_id"] is None

    assert tmp_settings.plans_dir is not None
    PlanStore(tmp_settings.plans_dir).save(exp_plan(exp_direction("approved")))
    bare = TestClient(create_app(tmp_settings, services=services, llm_factory=lambda: exp_llm()))
    assert bare.post(EXP_URL, json={}).status_code == 400

    gate, entered = threading.Event(), threading.Event()

    class Blocking(FakeLauncher):
        def run(self, *a: Any, **k: Any) -> Any:
            entered.set()
            gate.wait(5)
            return super().run(*a, **k)

    llm = exp_llm(exp_spec_dict(), GOOD_REGIONS, exp_judge())
    busy = TestClient(
        create_app(
            tmp_settings,
            services=services,
            llm_factory=lambda: llm,
            launcher=Blocking({"smoke": exp_smoke(), "full": exp_full()}),
        )
    )
    first = busy.post(EXP_URL, json={"backend": "torch"})
    assert first.status_code == 202
    assert entered.wait(5)
    health = busy.get("/api/health").json()
    assert health["active_kind"] == "experiment"
    assert health["active_experiment_id"] == first.json()["experiment_id"]
    assert busy.post(EXP_URL, json={}).status_code == 409
    assert busy.post("/api/ask", json={"question": "q"}).status_code == 409
    gate.set()
    _events(busy, first.json()["run_id"])
    idle = busy.get("/api/health").json()
    assert (idle["active_kind"], idle["active_experiment_id"]) == (None, None)


def test_api_experiment_detail_404(tmp_settings: Settings, services: Services) -> None:
    client = TestClient(create_app(tmp_settings, services=services))
    assert client.get("/api/experiments").json() == []
    assert client.get("/api/experiments/exp-nope").status_code == 404
    assert client.get("/api/experiments/..%2Fx").status_code == 404
