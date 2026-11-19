import json
from pathlib import Path
from typing import Any

import pytest

from research_agent.app import Services, build_services
from research_agent.arxiv_client import FakeArxivClient
from research_agent.config import Settings
from research_agent.eval.novelty import (
    NoveltyItem,
    load_novelty_dataset,
    run_novelty_eval,
)
from research_agent.llm.base import LLMError, Message
from research_agent.llm.fake import FakeLLM, fake_text
from research_agent.retrieval.embedders import HashEmbedder

DATASET = Path(__file__).parents[2] / "eval" / "datasets" / "novelty.yaml"
IDEA = "hopfield networks store patterns as attractors"


@pytest.fixture
def services(tmp_settings: Settings, tmp_path: Path) -> Services:
    svc = build_services(tmp_settings, embedder=HashEmbedder(), arxiv=FakeArxivClient({}))
    doc = tmp_path / "hopfield.txt"
    doc.write_text("Hopfield\n\nHopfield networks store patterns as attractors of an energy.")
    svc.ingestor.ingest_path(doc)
    return svc


def _queries() -> Any:
    return fake_text(json.dumps({"queries": ["hopfield patterns attractors"]}))


def _judge(verdict: str, cite: bool = True, reason: str = "r") -> Any:
    prior = [{"eids": ["E1"], "how_it_differs": "d"}] if cite else []
    body = {"verdict": verdict, "reason": reason, "eids": ["E1"], "prior_work": prior}
    return fake_text(json.dumps(body))


def _items(doc_id: str) -> list[NoveltyItem]:
    return [
        NoveltyItem(id="a", idea=IDEA, expected_verdict="done_before", expected_doc_ids=[doc_id]),
        NoveltyItem(id="b", idea=IDEA, expected_verdict="done_before", expected_doc_ids=[doc_id]),
        NoveltyItem(id="c", idea=IDEA, expected_verdict="incremental"),
        NoveltyItem(id="d", idea=IDEA, expected_verdict="novel"),
    ]


def test_novelty_eval_metrics_known_answer(tmp_settings: Settings, services: Services) -> None:
    doc_id = services.store.list_docs()[0].doc_id
    llm = FakeLLM(
        [
            _queries(), _judge("done_before"),  # a: correct, doc recalled
            _queries(), _judge("incremental"),  # b: wrong verdict, doc still recalled
            _queries(), _judge("incremental"),  # c: correct
            _queries(), _judge("novel", cite=False),  # d: correct
        ]
    )  # fmt: skip
    report = run_novelty_eval(_items(doc_id), tmp_settings, llm=llm, services=services)
    s = report.summary
    assert s["verdict_accuracy"] == 0.75
    assert s["done_before_recall"] == 1.0
    assert s["false_novel_rate"] == 0.0
    assert s["not_verified_count"] == 0
    assert s["n_items"] == 4 and s["llm_calls"] == 8 and s["model"] == "fake"
    assert [r.id for r in report.per_item] == ["a", "b", "c", "d"]
    first = report.per_item[0]
    assert (first.expected, first.got) == ("done_before", "done_before")
    assert first.prior_work == [doc_id] and first.reason == "r"
    assert report.per_item[3].prior_work == []
    path = Path(report.config["report_path"])
    assert path.parent == tmp_settings.runs_dir and path.name.startswith("eval-novelty-")
    assert json.loads(path.read_text())["summary"]["verdict_accuracy"] == 0.75


def test_false_novel_rate_counts_done_before_judged_novel(
    tmp_settings: Settings, services: Services
) -> None:
    doc_id = services.store.list_docs()[0].doc_id
    items = [
        NoveltyItem(id="a", idea=IDEA, expected_verdict="done_before", expected_doc_ids=[doc_id]),
        NoveltyItem(id="b", idea=IDEA, expected_verdict="done_before", expected_doc_ids=["9999.0"]),
    ]
    llm = FakeLLM([_queries(), _judge("novel", cite=False), _queries(), _judge("done_before")])
    s = run_novelty_eval(items, tmp_settings, llm=llm, services=services).summary
    assert s["false_novel_rate"] == 0.5
    assert s["done_before_recall"] == 0.0
    assert s["verdict_accuracy"] == 0.5


def test_not_verified_is_incorrect_and_counted(tmp_settings: Settings, services: Services) -> None:
    def boom(_: list[Message]) -> Any:
        raise LLMError("down")

    items = [NoveltyItem(id="a", idea=IDEA, expected_verdict="incremental")]
    report = run_novelty_eval(items, tmp_settings, llm=FakeLLM([boom]), services=services)
    assert report.per_item[0].got == "incremental"
    assert report.per_item[0].reason.startswith("not verified")
    assert report.summary["not_verified_count"] == 1
    assert report.summary["verdict_accuracy"] == 0.0


def test_doc_recall_matches_arxiv_prefixed_ids(tmp_settings: Settings, services: Services) -> None:
    doc_id = services.store.list_docs()[0].doc_id
    items = [
        NoveltyItem(
            id="a", idea=IDEA, expected_verdict="done_before", expected_doc_ids=[f"arxiv:{doc_id}"]
        )
    ]
    llm = FakeLLM([_queries(), _judge("done_before")])
    report = run_novelty_eval(items, tmp_settings, llm=llm, services=services)
    assert report.per_item[0].doc_recalled


def test_load_novelty_dataset_validates(tmp_path: Path) -> None:
    p = tmp_path / "d.yaml"
    p.write_text(
        "- {id: a, idea: x, expected_verdict: novel}\n- {id: a, idea: y, expected_verdict: novel}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_novelty_dataset(p)
    p.write_text("- {id: a, idea: x, expected_verdict: maybe}\n")
    with pytest.raises(ValueError):
        load_novelty_dataset(p)
    p.write_text("- {id: a, idea: x, expected_verdict: done_before}\n")
    with pytest.raises(ValueError, match="expected_doc_ids"):
        load_novelty_dataset(p)


def test_shipped_novelty_dataset_loads() -> None:
    items = load_novelty_dataset(DATASET)
    counts = {v: sum(i.expected_verdict == v for i in items) for v in ("done_before", "novel")}
    assert counts["done_before"] >= 4 and counts["novel"] >= 4


def test_eval_novelty_cli_prints_table_and_report_path(
    tmp_settings: Settings, services: Services, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from research_agent import cli

    ds = tmp_path / "ds.yaml"
    ds.write_text("- {id: a, idea: hopfield patterns, expected_verdict: novel}\n")
    monkeypatch.setattr(cli, "get_settings", lambda: tmp_settings)
    monkeypatch.setattr(cli, "build_services", lambda settings: services)
    monkeypatch.setattr(
        cli, "make_llm", lambda s, replay=False: FakeLLM([_queries(), _judge("novel", cite=False)])
    )
    res = CliRunner().invoke(cli.app, ["eval-novelty", str(ds)])
    assert res.exit_code == 0, res.output
    assert "verdict_accuracy: 1.00" in res.output and "eval-novelty-" in res.output
