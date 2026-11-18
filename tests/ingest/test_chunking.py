from research_agent.ingest.chunking import chunk_document


def _page(i: int, n: int = 600) -> str:
    sentence = f"Sentence number {i} talks about energy based models. "
    return (sentence * (n // len(sentence) + 1))[:n].strip() + "."


def test_chunk_ids_stable_and_sequential() -> None:
    pages = [(i + 1, _page(i)) for i in range(5)]
    chunks = chunk_document("d", pages)
    assert len(chunks) >= 2
    assert [c.chunk_id for c in chunks] == [f"d:{i:04d}" for i in range(len(chunks))]
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    assert chunks == chunk_document("d", pages)


def test_chunks_respect_target() -> None:
    pages = [(i + 1, _page(i)) for i in range(5)]
    for c in chunk_document("d", pages):
        assert len(c.text) <= 1200 + 150 + 100


def test_heading_sets_section() -> None:
    chunks = chunk_document("d", [(1, "2 Methods\n\nWe train the network with local rules.")])
    assert chunks[0].section == "2 Methods"
    assert "We train" in chunks[0].text


def test_overlap_present() -> None:
    pages = [(i + 1, _page(i)) for i in range(5)]
    chunks = chunk_document("d", pages)
    prev, cur = chunks[0].text, chunks[1].text
    found = [n for n in range(100, 151) if cur.startswith(prev[-n:])]
    assert found


def test_non_positive_target_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        chunk_document("d", [(1, _page(0))], target_chars=0)
