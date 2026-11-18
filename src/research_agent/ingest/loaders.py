from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_CHARS = 50


class UnsupportedFormat(Exception):
    pass


class EmptyDocument(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


@dataclass
class LoadedDoc:
    title: str
    pages: list[tuple[int, str]]


def _first_line(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:120]
    return None


def _finish(path: Path, title: str | None, pages: list[tuple[int, str]]) -> LoadedDoc:
    total = sum(len(t.strip()) for _, t in pages)
    if total < MIN_CHARS:
        raise EmptyDocument(path, "no extractable text (scanned or blank?)")
    if not title:
        title = next((fl for _, t in pages if (fl := _first_line(t))), None) or path.stem
    return LoadedDoc(title=title, pages=pages)


def _load_pdf(path: Path) -> LoadedDoc:
    import pymupdf

    with pymupdf.open(path) as doc:
        meta_title = (doc.metadata or {}).get("title") or ""
        pages = [(i + 1, _page_text(page)) for i, page in enumerate(doc)]
    return _finish(path, meta_title.strip() or None, pages)


def _page_text(page: Any) -> str:
    # get_text() emits no blank lines; join layout blocks so chunking sees paragraphs
    blocks = page.get_text("blocks", sort=True)
    return "\n\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip())


def _load_docx(path: Path) -> LoadedDoc:
    import docx

    d = docx.Document(str(path))
    text = "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    return _finish(path, (d.core_properties.title or "").strip() or None, [(1, text)])


def _load_text(path: Path) -> LoadedDoc:
    return _finish(path, None, [(1, path.read_text(encoding="utf-8", errors="replace"))])


def load_document(path: Path) -> LoadedDoc:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix in (".txt", ".md"):
        return _load_text(path)
    raise UnsupportedFormat(f"unsupported file type: {suffix or path.name}")

