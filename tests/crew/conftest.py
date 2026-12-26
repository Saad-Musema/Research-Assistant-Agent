from pathlib import Path

import pytest

from research_agent.arxiv_client import ArxivPaper, FakeArxivClient
from research_agent.config import Settings
from research_agent.crew.evidence import EvidenceStore
from research_agent.crew.tools import ToolContext
from research_agent.ingest.ingestor import Ingestor
from research_agent.ingest.store import ChunkStore
from research_agent.retrieval.embedders import HashEmbedder
from research_agent.retrieval.retriever import HybridRetriever

LIBRARY_DOCS = {
    "hopfield-notes": "Hopfield networks store patterns as attractors of an energy function. "
    "Modern Hopfield networks have exponential storage capacity.",
    "forgetting-notes": "Catastrophic forgetting occurs when sequential training overwrites "
    "earlier tasks. Replay and regularisation mitigate it.",
    "attention-notes": "Attention weighs token interactions with softmax over query key dot "
    "products in transformers.",
}

ARXIV_PAPERS = {
    "2401.00001": (
        ArxivPaper(
            "2401.00001",
            "Predictive Coding Survey",
            ("A. Author",),
            2024,
            "A survey of predictive coding in the brain.",
            "http://arxiv.org/pdf/2401.00001",
        ),
        "Predictive coding minimises prediction error in hierarchical models. " * 5,
    ),
    "2402.00002": (
        ArxivPaper(
            "2402.00002",
            "Continual Learning with Replay",
            ("B. Author", "C. Author"),
            2024,
            "Replay buffers reduce forgetting in continual learning.",
            "http://arxiv.org/pdf/2402.00002",
        ),
        "Replay buffers reduce catastrophic forgetting across tasks. " * 5,
    ),
}


@pytest.fixture
def tool_ctx(tmp_settings: Settings, tmp_path: Path) -> ToolContext:
    assert tmp_settings.papers_dir is not None
    assert tmp_settings.index_dir is not None
    assert tmp_settings.db_path is not None
    tmp_settings.data_dir.mkdir(parents=True, exist_ok=True)
    store = ChunkStore(tmp_settings.db_path)
    retriever = HybridRetriever(store, HashEmbedder(), tmp_settings.index_dir)
    ingestor = Ingestor(
        store, retriever, tmp_settings.chunk_target_chars, tmp_settings.chunk_overlap_chars
    )
    docs_dir = tmp_path / "lib"
    docs_dir.mkdir()
    for name, text in LIBRARY_DOCS.items():
        (docs_dir / f"{name}.txt").write_text(f"{name}\n\n{text}")
    ingestor.ingest_dir(docs_dir)
    return ToolContext(
        store=store,
        retriever=retriever,
        evidence=EvidenceStore(),
        arxiv=FakeArxivClient(ARXIV_PAPERS),
        ingestor=ingestor,
        papers_dir=tmp_settings.papers_dir,
        retrieval_k=tmp_settings.retrieval_k,
        ingest_budget=tmp_settings.scout_ingest_budget,
    )
