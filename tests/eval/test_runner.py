import json
from pathlib import Path

import pytest

from research_agent.app import Services, build_services
from research_agent.arxiv_client import FakeArxivClient
from research_agent.config import Settings
from research_agent.crew.messages import Brief
from research_agent.eval import runner as runner_mod
from research_agent.eval.dataset import EvalItem
from research_agent.eval.runner import EvalReport, ItemResult, run_eval, summarize
from research_agent.llm.base import LLM, LLMError, LLMResponse, Message
from research_agent.llm.cache import CachedLLM
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.types import Evidence

Q_YES = "What do Hopfield networks store?"
Q_NO = "What is the airspeed of a swallow?"


@pytest.fixture
def services(tmp_settings: Settings, tmp_path: Path) -> Services:
    svc = build_services(tmp_settings, embedder=HashEmbedder(), arxiv=FakeArxivClient({}))
    doc = tmp_path / "hopfield.txt"
    doc.write_text("Hopfield\n\nHopfield networks store patterns as attractors of an energy.")
    svc.ingestor.ingest_path(doc)
    return svc


def _answerable() -> list:  # type: ignore[type-arg]
    plan = {"sub_questions": [{"id": "q1", "text": Q_YES, "route": "library"}]}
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


def _unanswerable() -> list:  # type: ignore[type-arg]
    plan = {"sub_questions": [{"id": "q1", "text": Q_NO, "route": "library"}]}
    return [fake_text(json.dumps(plan)), fake_text("nothing relevant")]


def test_run_eval_two_items_two_repeats(tmp_settings: Settings, services: Services) -> None:
    doc_id = services.store.list_docs()[0].doc_id
    items = [
        EvalItem(id="yes", question=Q_YES, answerable=True, expected_doc_ids=[doc_id]),
        EvalItem(id="no", question=Q_NO, answerable=False),
    ]
    seen: list[int] = []

    def factory(r: int) -> LLM:
        seen.append(r)
        return FakeLLM(_answerable() + _unanswerable())

    report = run_eval(
        items, tmp_settings, llm_factory=factory, services=services, repeats=2, concurrency=1
    )
    assert seen == [0, 1]
    assert len(report.per_item) == 4
    assert [(r.item_id, r.repeat) for r in report.per_item] == [
        ("yes", 0), ("no", 0), ("yes", 1), ("no", 1),
    ]  # fmt: skip
    assert report.summary["refusal_correct"] == {"mean": 1.0, "std": 0.0, "n": 2}
    assert report.summary["doc_recall"]["mean"] == 1.0
    assert report.summary["doc_recall"]["n"] == 2
    assert report.summary["citation_validity"]["mean"] == 1.0
    assert report.summary["errors"] == 0
    assert report.summary["status_supported"] == 2 and report.summary["status_refused"] == 2
    assert {"latency_p50_ms", "latency_p95_ms", "mean_input_tokens"} <= set(report.summary)
    assert report.n_items == 2 and report.repeats == 2
    assert report.config["model"] == "fake"
    assert all(r.run_id for r in report.per_item)
    assert report.per_item[0].refusal_correct == 1.0
    assert report.per_item[1].doc_recall is None


class _Boom:
    model = "boom"

    def chat(self, messages: list[Message], *a: object, **k: object) -> LLMResponse:
        raise RuntimeError("provider down")


def test_run_eval_item_error_is_recorded(tmp_settings: Settings, services: Services) -> None:
    items = [EvalItem(id="yes", question=Q_YES, answerable=True)]
    report = run_eval(
        items, tmp_settings, llm_factory=lambda r: _Boom(), services=services, repeats=1
    )
    (res,) = report.per_item
    assert res.status == "error" and res.error and "provider down" in res.error
    assert res.refusal_correct == 0.0
    assert report.summary["errors"] == 1
    assert report.summary["refusal_correct"]["mean"] == 0.0


def test_report_written_and_roundtrips(tmp_settings: Settings, services: Services) -> None:
    items = [EvalItem(id="no", question=Q_NO, answerable=False)]
    report = run_eval(
        items, tmp_settings, llm_factory=lambda r: FakeLLM(_unanswerable()),
        services=services, repeats=1,
    )  # fmt: skip
    files = list(tmp_settings.runs_dir.glob("eval-*.json"))
    assert len(files) == 1
    assert EvalReport.model_validate_json(files[0].read_text()) == report


def _draft_script(eid: str) -> list:  # type: ignore[type-arg]
    s = _answerable()
    draft = {
        "answer_markdown": f"They store patterns [{eid}].",
        "claims": [{"text": "They store patterns.", "eids": [eid]}],
    }
    s[3] = fake_text(json.dumps(draft))
    return s


def test_citation_validity_penalises_unknown_eids(
    tmp_settings: Settings, services: Services
) -> None:
    settings = tmp_settings.model_copy(update={"max_corrections": 0})
    items = [EvalItem(id="yes", question=Q_YES, answerable=True)]
    report = run_eval(
        items, settings, llm_factory=lambda r: FakeLLM(_draft_script("E17")),
        services=services, repeats=1,
    )  # fmt: skip
    assert report.per_item[0].citation_validity == 0.0


def _res(rep: int, **kw: object) -> ItemResult:
    return ItemResult(item_id="i", repeat=rep, status="supported", **kw)  # type: ignore[arg-type]


def test_std_is_over_repeat_means() -> None:
    rs = [
        _res(0, doc_recall=1.0), _res(0, doc_recall=0.0),
        _res(1, doc_recall=1.0), _res(1, doc_recall=0.0),
    ]  # fmt: skip
    m = summarize(rs)["doc_recall"]
    assert m == {"mean": 0.5, "std": 0.0, "n": 2}


def test_degraded_item_is_not_a_correct_refusal(tmp_settings: Settings, services: Services) -> None:
    settings = tmp_settings.model_copy(update={"max_corrections": 0})

    def boom(_: list[Message]) -> LLMResponse:
        raise LLMError("429")

    items = [EvalItem(id="no", question=Q_YES, answerable=False)]
    script = [*_answerable()[:3], boom]
    report = run_eval(
        items, settings, llm_factory=lambda r: FakeLLM(script), services=services, repeats=1
    )
    (res,) = report.per_item
    assert res.status == "refused" and res.degraded
    assert res.refusal_correct == 0.0
    assert report.summary["degraded"] == 1


def test_cached_fraction_and_config(tmp_settings: Settings, services: Services) -> None:
    items = [EvalItem(id="yes", question=Q_YES, answerable=True)]
    assert tmp_settings.cache_dir is not None

    def factory(r: int) -> LLM:
        return CachedLLM(FakeLLM(_answerable()), tmp_settings.cache_dir)  # type: ignore[arg-type]

    first = run_eval(items, tmp_settings, llm_factory=factory, services=services, repeats=1)
    second = run_eval(
        items, tmp_settings, llm_factory=factory, services=services, repeats=1, replay=True
    )
    assert first.summary["cached_fraction"] == 0.0
    assert second.summary["cached_fraction"] == 1.0
    assert second.config["replay"] is True and first.config["replay"] is False


def test_precision_counts_library_citations_only(
    tmp_settings: Settings, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ev(eid: str, doc: str, source: str) -> Evidence:
        return Evidence(eid, f"c-{eid}", doc, doc, None, "t", source)  # type: ignore[arg-type]

    def fake_ask(settings: Settings, question: str, **kw: object) -> tuple[Brief, Path]:
        brief = Brief(
            run_id="r", question=question, answer_markdown="a [E1][E2]", status="supported",
            citations=[ev("E1", "lib", "library"), ev("E2", "2401.1", "arxiv")],
            cited_eids_raw=["E1", "E2"],
        )  # fmt: skip
        return brief, runner_mod_trace

    runner_mod_trace = tmp_settings.runs_dir / "x.json"
    tmp_settings.runs_dir.mkdir(parents=True, exist_ok=True)
    from research_agent.trace.recorder import RunRecorder

    RunRecorder("q", {}).save(tmp_settings.runs_dir)
    runner_mod_trace = next(tmp_settings.runs_dir.glob("*.json"))
    monkeypatch.setattr(runner_mod, "ask", fake_ask)
    items = [EvalItem(id="yes", question=Q_YES, answerable=True, expected_doc_ids=["lib"])]
    report = run_eval(
        items, tmp_settings, llm_factory=lambda r: FakeLLM([]), services=services, repeats=1
    )
    assert report.per_item[0].citation_precision == 1.0
