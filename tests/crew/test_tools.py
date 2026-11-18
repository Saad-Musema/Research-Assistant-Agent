from research_agent.crew.tools import ToolContext, default_registry
from research_agent.llm.base import ToolCall


def _call(name: str, **args: object) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=dict(args))


def test_registry_unknown_tool_is_error_outcome(tool_ctx: ToolContext) -> None:
    out = default_registry().call(_call("nope"), tool_ctx)
    assert out.ok is False and out.text.startswith("ERROR:")


def test_registry_bad_args_is_error_outcome(tool_ctx: ToolContext) -> None:
    out = default_registry().call(_call("search_library"), tool_ctx)
    assert out.ok is False and out.text.startswith("ERROR:")


def test_specs() -> None:
    specs = default_registry().specs(["search_library", "read_chunk"])
    assert [s.name for s in specs] == ["search_library", "read_chunk"]
    assert "query" in specs[0].parameters["properties"]


def test_search_library_adds_evidence(tool_ctx: ToolContext) -> None:
    out = default_registry().call(_call("search_library", query="Hopfield"), tool_ctx)
    assert out.ok and out.new_eids
    assert all(tool_ctx.evidence.get(e) for e in out.new_eids)
    assert f'<evidence id="{out.new_eids[0]}"' in out.text
    assert "Hopfield" in tool_ctx.evidence.get(out.new_eids[0]).text  # type: ignore[union-attr]


def test_search_library_no_results(tool_ctx: ToolContext) -> None:
    for c in tool_ctx.store.all_chunks():
        tool_ctx.retriever.remove_doc(c.doc_id)
    out = default_registry().call(_call("search_library", query="zzz"), tool_ctx)
    assert out.text == "No results in library for: zzz"


def test_read_chunk_neighbors(tool_ctx: ToolContext) -> None:
    reg = default_registry()
    first = reg.call(_call("search_library", query="attention softmax", k=1), tool_ctx)
    out = reg.call(_call("read_chunk", eid=first.new_eids[0], neighbors=1), tool_ctx)
    assert out.ok and first.new_eids[0] in out.new_eids


def test_read_chunk_arxiv_and_unknown(tool_ctx: ToolContext) -> None:
    reg = default_registry()
    s = reg.call(_call("search_arxiv", query="predictive"), tool_ctx)
    out = reg.call(_call("read_chunk", eid=s.new_eids[0]), tool_ctx)
    assert not out.ok and "arxiv" in out.text
    assert not reg.call(_call("read_chunk", eid="E99"), tool_ctx).ok


def test_search_arxiv(tool_ctx: ToolContext) -> None:
    out = default_registry().call(_call("search_arxiv", query="predictive coding"), tool_ctx)
    assert out.ok and out.new_eids
    assert "2401.00001" in out.text and "[E" in out.text


def test_search_arxiv_disabled(tool_ctx: ToolContext) -> None:
    tool_ctx.arxiv_enabled = False
    out = default_registry().call(_call("search_arxiv", query="x"), tool_ctx)
    assert not out.ok and out.text == "ERROR: arxiv disabled"


def test_ingest_arxiv(tool_ctx: ToolContext) -> None:
    before = tool_ctx.store.count_chunks()
    out = default_registry().call(_call("ingest_arxiv", arxiv_id="2401.00001"), tool_ctx)
    assert out.ok and out.text.startswith("ingested 2401.00001: ")
    assert tool_ctx.store.count_chunks() > before
    doc = tool_ctx.store.get_doc("2401.00001")
    assert doc is not None and doc.origin == "arxiv" and doc.year == 2024
    assert tool_ctx.ingested == ["2401.00001"]


def test_ingest_arxiv_budget(tool_ctx: ToolContext) -> None:
    tool_ctx.ingest_budget = 1
    reg = default_registry()
    assert reg.call(_call("ingest_arxiv", arxiv_id="2401.00001"), tool_ctx).ok
    out = reg.call(_call("ingest_arxiv", arxiv_id="2402.00002"), tool_ctx)
    assert out.ok is False


def test_ingest_arxiv_idempotent(tool_ctx: ToolContext) -> None:
    reg = default_registry()
    reg.call(_call("ingest_arxiv", arxiv_id="2401.00001"), tool_ctx)
    n = tool_ctx.store.count_chunks()
    out = reg.call(_call("ingest_arxiv", arxiv_id="2401.00001"), tool_ctx)
    assert "already in library" in out.text
    assert tool_ctx.store.count_chunks() == n


def test_ingest_arxiv_unknown_id(tool_ctx: ToolContext) -> None:
    out = default_registry().call(_call("ingest_arxiv", arxiv_id="9999.99999"), tool_ctx)
    assert not out.ok and out.text.startswith("ERROR:")


def test_ingest_arxiv_metadata_matches_id(tool_ctx: ToolContext) -> None:
    default_registry().call(_call("ingest_arxiv", arxiv_id="2402.00002"), tool_ctx)
    doc = tool_ctx.store.get_doc("2402.00002")
    assert doc is not None and doc.title == "Continual Learning with Replay"
    assert doc.authors == ("B. Author", "C. Author")
