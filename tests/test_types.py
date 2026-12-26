from pathlib import Path

import pytest
from pydantic import SecretStr

from research_agent.config import Settings
from research_agent.types import Chunk, DocMeta, Evidence, Hit, Usage


def test_settings_paths_derive_from_data_dir() -> None:
    s = Settings(data_dir=Path("/x"))
    assert s.db_path == Path("/x/library.db")
    assert s.index_dir == Path("/x/index")
    assert s.cache_dir == Path("/x/cache/llm")
    assert s.papers_dir == Path("/x/papers")


def test_settings_explicit_paths_not_overridden() -> None:
    s = Settings(data_dir=Path("/x"), db_path=Path("/y/db.sqlite"))
    assert s.db_path == Path("/y/db.sqlite")
    assert s.index_dir == Path("/x/index")


def test_settings_defaults() -> None:
    s = Settings()
    assert s.rrf_k == 60
    assert s.retrieval_k == 8
    assert s.chunk_target_chars == 1200
    assert s.chunk_overlap_chars == 150
    assert s.temperature == 0.2
    assert s.max_corrections == 1
    assert s.max_tool_steps == 20
    assert s.max_llm_calls == 40
    assert s.agent_max_steps == 6
    assert s.scout_ingest_budget == 3
    assert s.provider == "openai_compat"


def test_settings_env_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RA_RRF_K", "10")
    monkeypatch.setenv("RA_API_KEY", "secret")
    s = Settings()
    assert s.rrf_k == 10
    assert isinstance(s.api_key, SecretStr)


def test_tmp_settings_fixture(tmp_settings: Settings, tmp_path: Path) -> None:
    assert tmp_settings.provider == "fake"
    assert tmp_settings.db_path == tmp_path / "data" / "library.db"
    assert tmp_settings.runs_dir == tmp_path / "runs"


def test_types_are_frozen_and_usable() -> None:
    c = Chunk("c1", "d1", 0, "text", None, None)
    with pytest.raises(AttributeError):
        c.text = "x"  # type: ignore[misc]
    d = DocMeta("d1", "T", "file", None)
    assert d.authors == () and d.year is None
    h = Hit("c1", 0.5, {"dense": 1, "sparse": 3})
    assert h.ranks["sparse"] == 3
    e = Evidence("E1", "c1", "d1", "T", 2, "text", "library")
    assert e.source == "library"
    assert Usage().input_tokens == 0
