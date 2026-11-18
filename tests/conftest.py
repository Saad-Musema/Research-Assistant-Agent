from pathlib import Path

import pytest

from research_agent.config import Settings


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", runs_dir=tmp_path / "runs", provider="fake")
