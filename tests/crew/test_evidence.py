from research_agent.arxiv_client import ArxivPaper
from research_agent.crew.evidence import EvidenceStore
from research_agent.types import Chunk, DocMeta

META = DocMeta("d", "Doc Title", "file", None)


def _chunk(i: int, page: int | None = None) -> Chunk:
    return Chunk(f"d:{i:04d}", "d", i, f"text {i}", page, None)


def test_evidence_ids_sequential_and_deduped() -> None:
    ev = EvidenceStore()
    a, b = _chunk(0), _chunk(1)
    eids = [ev.add_chunk(c, META).eid for c in (a, b, a)]
    assert eids == ["E1", "E2", "E1"]
    assert len(ev.all()) == 2
    assert ev.get("E2") is not None and ev.get("E9") is None


def test_render_contains_eid_and_title() -> None:
    ev = EvidenceStore()
    ev.add_chunk(_chunk(0, page=4), META)
    out = ev.render()
    assert out.startswith('<evidence id="E1" source="library" title="Doc Title" page="4">\ntext 0')
    assert ev.render(["E7"]) == ""


def test_render_truncates() -> None:
    ev = EvidenceStore()
    ev.add_chunk(Chunk("d:0000", "d", 0, "x" * 500, None, None), META)
    assert len(ev.render(max_chars=100).split("\n")[1]) <= 100


def test_add_abstract() -> None:
    ev = EvidenceStore()
    p = ArxivPaper("2401.1", "T", ("A",), 2024, "abs", "u")
    e = ev.add_abstract(p)
    assert (e.chunk_id, e.source, e.text) == ("arxiv:2401.1:abstract", "arxiv", "abs")
    assert ev.add_abstract(p).eid == e.eid
