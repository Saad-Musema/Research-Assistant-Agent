from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, Field


class EvalItem(BaseModel):
    id: str
    question: str
    answerable: bool
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)


def load_dataset(path: Path) -> list[EvalItem]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: dataset must be a YAML list of items")  # noqa: TRY004
    items = [EvalItem.model_validate(r) for r in raw]
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"duplicate item id: {item.id}")
        seen.add(item.id)
    return items
