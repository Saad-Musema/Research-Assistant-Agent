from pathlib import Path

import pymupdf
import pytest

from research_agent.ingest.loaders import EmptyDocument, UnsupportedFormat, load_document


def test_load_txt_and_md(tmp_path: Path) -> None:
    body = "My Title\n\n" + "First paragraph of text here. " * 3 + "\n\n" + "Second paragraph. " * 3
    for name in ("a.txt", "a.md"):
        p = tmp_path / name
        p.write_text(body)
        doc = load_document(p)
        assert len(doc.pages) == 1
        assert doc.title == "My Title"


def test_empty_pdf_raises(tmp_path: Path) -> None:
    p = tmp_path / "blank.pdf"
    d = pymupdf.open()
    d.new_page()
    d.save(p)
    with pytest.raises(EmptyDocument):
        load_document(p)


def test_unsupported(tmp_path: Path) -> None:
    p = tmp_path / "a.xyz"
    p.write_text("x")
    with pytest.raises(UnsupportedFormat):
        load_document(p)


def test_pdf_headings_become_sections(tmp_path: Path) -> None:
    from research_agent.ingest.chunking import chunk_document

    p = tmp_path / "paper.pdf"
    d = pymupdf.open()
    page = d.new_page()
    body_a = "We train the network with local prediction errors on every layer."
    body_b = "Accuracy improves over the baseline on all benchmarks we tried."
    for y, text in [(100, "2 Methods"), (200, body_a), (400, "3 Results"), (500, body_b)]:
        page.insert_text((72, y), text)
    d.save(p)
    loaded = load_document(p)
    chunks = chunk_document("paper", loaded.pages, target_chars=100, overlap_chars=0)
    by_section = {c.section: c.text for c in chunks}
    assert set(by_section) == {"2 Methods", "3 Results"}
    assert by_section["2 Methods"].startswith("2 Methods\n") and body_a in by_section["2 Methods"]
    assert body_b in by_section["3 Results"]
