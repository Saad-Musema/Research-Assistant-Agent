from dataclasses import replace

from research_agent.export.bibtex import to_bibtex
from research_agent.types import DocMeta

from .conftest import DOCS, KIRK, ev, make_brief


def test_bibtex_arxiv_entry() -> None:
    out = to_bibtex(make_brief("a [E1]", citations=[ev("E1", KIRK.doc_id, 4)]), DOCS)
    assert out.startswith("@misc{kirkpatrick2016overcoming,")
    assert "eprint = {1612.00796}" in out
    assert "archivePrefix = {arXiv}" in out
    assert "author = {James Kirkpatrick and Razvan Pascanu}" in out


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


def _one(title: str, authors: tuple[str, ...] = ("A B",)) -> str:
    meta = DocMeta("x", title, "file", None, authors, 2020)
    return to_bibtex(make_brief("a [E1]", citations=[ev("E1", "x", None)]), {"x": meta})


def test_bibtex_escapes_latex_specials() -> None:
    out = _one(r"\emph{x} 50% & $y$ #1 a_b c^d e~f")
    assert r"title = {{\textbackslash{}emph\{x\} 50\% \& \$y\$ \#1 a\_b c\^{}d e\~{}f}}" in out
    assert out.count("{") == out.count("}") + out.count(r"\{") - out.count(r"\}")


def test_bibtex_author_with_and_is_braced() -> None:
    out = _one("T", ("Ann Lee", "Research and Development Lab"))
    assert "author = {Ann Lee and {Research and Development Lab}}" in out


def test_bibtex_non_ascii_survives() -> None:
    assert "Müller" in _one("Über Größe", ("Zoë Müller",))


def test_bibtex_abstract_and_library_chunk_one_entry() -> None:
    abstract = replace(ev("E1", "arxiv:2401.00001", None, "Paper x"), source="arxiv")
    chunk = ev("E2", "2401.00001", 3, "Paper x")
    out = to_bibtex(make_brief("a [E1] b [E2]", citations=[abstract, chunk]), {})
    assert out.count("@misc{") == 1
    assert "eprint = {2401.00001}" in out and "arxiv:" not in out
    assert "archivePrefix = {arXiv}" in out


def test_bibtex_keys_unique_after_suffixing() -> None:
    metas = {
        "a": DocMeta("a", "Foo one", "file", None, ("X Smith",), 2020),
        "b": DocMeta("b", "Foo two", "file", None, ("X Smith",), 2020),
        "c": DocMeta("c", "Foo three", "file", None, ("X Smith",), 2020),
    }
    cites = [ev(f"E{i}", d, None) for i, d in enumerate("abc", 1)]
    out = to_bibtex(make_brief("[E1] [E2] [E3]", citations=cites), metas)
    keys = [line[6:-1] for line in out.splitlines() if line.startswith("@misc{")]
    assert len(set(keys)) == 3
