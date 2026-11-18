import json
from pathlib import Path

import pytest

from research_agent.app import Services, build_services
from research_agent.arxiv_client import FakeArxivClient
from research_agent.config import Settings
from research_agent.eval.dataset import EvalItem
from research_agent.eval.runner import EvalReport, run_eval
from research_agent.llm.base import LLM, LLMResponse, Message
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.retrieval.embedders import HashEmbedder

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
    verdict = {"verdicts": [{"claim": "They store patterns.", "supported": True, "reason": "r"}]}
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
    assert report.summary["refusal_correct"] == {"mean": 1.0, "std": 0.0, "n": 4}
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
    assert res.refusal_correct is None
    assert report.summary["errors"] == 1


def test_report_written_and_roundtrips(tmp_settings: Settings, services: Services) -> None:
    items = [EvalItem(id="no", question=Q_NO, answerable=False)]
    report = run_eval(
        items, tmp_settings, llm_factory=lambda r: FakeLLM(_unanswerable()),
        services=services, repeats=1,
    )  # fmt: skip
    files = list(tmp_settings.runs_dir.glob("eval-*.json"))
    assert len(files) == 1
    assert EvalReport.model_validate_json(files[0].read_text()) == report
