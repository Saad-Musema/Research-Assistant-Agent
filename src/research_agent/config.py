from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RA_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    data_dir: Path = Path("data")
    db_path: Path | None = None
    index_dir: Path | None = None
    cache_dir: Path | None = None
    papers_dir: Path | None = None
    runs_dir: Path = Path("runs")
    plans_dir: Path | None = None
    experiments_dir: Path = Path("experiments")
    mnist_path: Path | None = None

    provider: Literal["openai_compat", "anthropic", "fake"] = "openai_compat"
    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    rrf_k: int = 60
    retrieval_k: int = 8
    retrieval_max_per_doc: int | None = 2
    chunk_target_chars: int = 1200
    chunk_overlap_chars: int = 150
    temperature: float = 0.2
    max_corrections: int = 1
    max_tool_steps: int = 20
    max_llm_calls: int = 40
    agent_max_steps: int = 6
    scout_ingest_budget: int = 3
    plan_max_directions: int = 3
    plan_max_llm_calls: int = 16

    @model_validator(mode="after")
    def _derive_paths(self) -> "Settings":
        if self.db_path is None:
            self.db_path = self.data_dir / "library.db"
        if self.index_dir is None:
            self.index_dir = self.data_dir / "index"
        if self.cache_dir is None:
            self.cache_dir = self.data_dir / "cache" / "llm"
        if self.papers_dir is None:
            self.papers_dir = self.data_dir / "papers"
        if self.plans_dir is None:
            self.plans_dir = self.runs_dir / "plans"
        if self.mnist_path is None:
            self.mnist_path = self.data_dir / "mnist.npz"
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
