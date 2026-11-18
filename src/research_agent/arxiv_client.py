import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_ID_RE = re.compile(r"\d{4}\.\d{4,5}(v\d+)?")


@dataclass(frozen=True)
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: tuple[str, ...]
    year: int
    summary: str
    pdf_url: str


class ArxivClient(Protocol):
    def search(self, query: str, max_results: int) -> list[ArxivPaper]: ...

    def download_pdf(self, arxiv_id: str, dest_dir: Path) -> Path: ...


class ArxivAPIClient:
    def search(self, query: str, max_results: int) -> list[ArxivPaper]:
        import arxiv

        if _ID_RE.fullmatch(query):
            search = arxiv.Search(id_list=[query])
        else:
            search = arxiv.Search(
                query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance
            )
        return [
            ArxivPaper(
                arxiv_id=re.sub(r"v\d+$", "", r.get_short_id()),
                title=" ".join(r.title.split()),
                authors=tuple(a.name for a in r.authors),
                year=r.published.year,
                summary=" ".join(r.summary.split()),
                pdf_url=r.pdf_url or "",
            )
            for r in arxiv.Client().results(search)
        ]

    def download_pdf(self, arxiv_id: str, dest_dir: Path) -> Path:
        import arxiv

        dest_dir.mkdir(parents=True, exist_ok=True)
        existing = dest_dir / f"{arxiv_id}.pdf"
        if existing.exists() and existing.stat().st_size > 0:
            return existing
        paper = next(arxiv.Client().results(arxiv.Search(id_list=[arxiv_id])))
        # arxiv>=4 no longer ships download helpers; fetch pdf_url directly.
        req = urllib.request.Request(paper.pdf_url, headers={"User-Agent": "research-agent/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            raise ValueError(f"arXiv returned non-PDF content for {arxiv_id}")
        tmp = existing.with_suffix(".pdf.part")
        tmp.write_bytes(data)
        tmp.replace(existing)
        return existing


class FakeArxivClient:
    def __init__(self, papers: dict[str, tuple[ArxivPaper, str]]) -> None:
        self.papers = papers

    def search(self, query: str, max_results: int) -> list[ArxivPaper]:
        if query in self.papers:
            return [self.papers[query][0]]
        return [p for p, _ in self.papers.values()][:max_results]

    def download_pdf(self, arxiv_id: str, dest_dir: Path) -> Path:
        if arxiv_id not in self.papers:
            raise KeyError(f"unknown arxiv id: {arxiv_id}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"{arxiv_id}.txt"
        path.write_text(self.papers[arxiv_id][1])
        return path
