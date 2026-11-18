from research_agent.crew.analyst import Analyst
from research_agent.crew.base import Budget
from research_agent.crew.librarian import make_librarian
from research_agent.crew.messages import AgentTask
from research_agent.crew.scout import make_scout
from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.fake import FakeLLM, fake_text, fake_tool
from research_agent.trace.recorder import RunRecorder


def test_scout_ingests_then_library_finds(tool_ctx: ToolContext) -> None:
    llm = FakeLLM(
        [
            fake_tool("ingest_arxiv", arxiv_id="2402.00002"),
            fake_tool("search_library", query="replay buffers catastrophic forgetting"),
            fake_text("ingested and searched"),
        ]
    )
    scout = make_scout(
        llm, default_registry(), RunRecorder("q", {}), Budget(20, 20)
    )
    task = AgentTask(task_id="t", agent="scout", instruction="find replay papers")
    res = scout.run(task, tool_ctx)
    assert res.ok and tool_ctx.ingested == ["2402.00002"]
    docs = {tool_ctx.evidence.get(e).doc_id for e in res.evidence_ids}  # type: ignore[union-attr]
    assert "2402.00002" in docs


def test_librarian_tools_are_restricted() -> None:
    lib = make_librarian(
        FakeLLM([]), default_registry(), RunRecorder("q", {}), Budget(5, 5)
    )
    assert lib.tool_names == ["search_library", "read_chunk"]


def test_analyst_drops_rows_with_unknown_eids(tool_ctx: ToolContext) -> None:
    tool_ctx.evidence.add_abstract(tool_ctx.arxiv.search("predictive", 1)[0])
    rows = (
        '{"rows": ['
        '{"paper": "A", "method": "m", "data": "d", "result": "r", "eids": ["E1"]},'
        '{"paper": "B", "method": "m", "data": "d", "result": "r", "eids": ["E99"]},'
        '{"paper": "C", "method": "m", "data": "d", "result": "r", "eids": []}'
        "]}"
    )
    rec = RunRecorder("q", {})
    analyst = Analyst(FakeLLM([fake_text(rows)]), rec, Budget(5, 5))
    out = analyst.compare("compare", tool_ctx.evidence)
    assert [r.paper for r in out] == ["A"]
    assert [s.kind for s in rec.run().steps] == ["llm"]
