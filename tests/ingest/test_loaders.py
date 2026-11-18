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
