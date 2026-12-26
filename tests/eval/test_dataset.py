from pathlib import Path

import pytest

from research_agent.eval.dataset import EvalItem, load_dataset


def test_load_dataset_defaults(tmp_path: Path) -> None:
    p = tmp_path / "d.yaml"
    p.write_text(
        "- id: a\n  question: q1\n  answerable: true\n  expected_doc_ids: [x]\n"
        "- id: b\n  question: q2\n  answerable: false\n"
    )
    items = load_dataset(p)
    assert items == [
        EvalItem(id="a", question="q1", answerable=True, expected_doc_ids=["x"]),
        EvalItem(id="b", question="q2", answerable=False),
    ]
    assert items[1].expected_doc_ids == [] and items[1].expected_keywords == []


def test_duplicate_ids_raise(tmp_path: Path) -> None:
    p = tmp_path / "d.yaml"
    p.write_text(
        "- {id: a, question: q, answerable: true}\n- {id: a, question: r, answerable: false}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(p)


def test_non_list_raises(tmp_path: Path) -> None:
    p = tmp_path / "d.yaml"
    p.write_text("id: a\n")
    with pytest.raises(ValueError, match="list"):
        load_dataset(p)
