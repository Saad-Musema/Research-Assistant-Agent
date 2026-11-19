from research_agent.export.bibtex import to_bibtex
from research_agent.types import DocMeta

from .conftest import DOCS, KIRK, ev, make_brief


def test_bibtex_arxiv_entry() -> None:
    out = to_bibtex(make_brief("a [E1]", citations=[ev("E1", KIRK.doc_id, 4)]), DOCS)
    assert out.startswith("@article{kirkpatrick2016overcoming,")
    assert "eprint = {1612.00796}" in out
    assert "archivePrefix = {arXiv}" in out
    assert "James Kirkpatrick and Razvan Pascanu" in out


def test_bibtex_file_entry() -> None:
    out = to_bibtex(make_brief("a [E3]"), DOCS)
    assert "@misc{" in out and "note = {local file}" in out


def test_bibtex_key_collision_suffix() -> None:
    other = DocMeta("1999.1", "Overcoming limits", "arxiv", None, ("Ann Kirkpatrick",), 2016)
    docs = {**DOCS, other.doc_id: other}
    brief = make_brief(
        "a [E1] b [E2]", citations=[ev("E1", KIRK.doc_id, 1), ev("E2", other.doc_id, 2)]
    )
    out = to_bibtex(brief, docs)
    assert "{kirkpatrick2016overcominga," in out
    assert "{kirkpatrick2016overcomingb," in out


def test_bibtex_key_ascii_and_stopwords() -> None:
    meta = DocMeta("x", "The Role of Memory", "file", None, ("Zoë Müller-Ñ Łukasz",), 2020)
    out = to_bibtex(make_brief("a [E1]", citations=[ev("E1", "x", None)]), {"x": meta})
    assert "{ukasz2020role," in out


def test_bibtex_empty_for_no_citations() -> None:
    assert to_bibtex(make_brief("none", status="refused", citations=[]), DOCS) == ""
