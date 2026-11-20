import pytest

from research_agent.experiments.splice import SpliceError, splice

TEMPLATE = """import numpy as np


class Harness:
    def build(self):
        # --- AGENT: model ---
        raise NotImplementedError
        # --- AGENT: model end ---

    def fit(self):
        # --- AGENT: train_task ---
        pass
        # --- AGENT: train_task end ---
        return 1
"""


def test_splice_replaces_only_regions_and_restores_template() -> None:
    out = splice(TEMPLATE, {"model": "x = 1\nif x:\n    y = 2", "train_task": "z = 3"})
    lines = out.splitlines()
    assert "        x = 1" in lines and "            y = 2" in lines
    assert "        z = 3" in lines
    assert "raise NotImplementedError" not in out
    assert lines[:5] == TEMPLATE.splitlines()[:5]
    assert out.endswith("        return 1\n")
    restored = splice(TEMPLATE, {"model": "raise NotImplementedError", "train_task": "pass"})
    assert restored == TEMPLATE
    assert splice(TEMPLATE, {}) == TEMPLATE


def test_splice_reindents_to_marker_level() -> None:
    out = splice(TEMPLATE, {"model": "    a = 1\n\n    b = 2"})
    assert "        a = 1\n\n        b = 2\n" in out


@pytest.mark.parametrize(
    "body",
    [
        "# --- AGENT: model end ---\nimport os",
        "x = 1  # --- AGENT: train_task ---",
        "# --- AGENT: model ---",
    ],
)
def test_splice_rejects_marker_injection(body: str) -> None:
    with pytest.raises(SpliceError):
        splice(TEMPLATE, {"model": body})


def test_splice_rejects_missing_or_duplicate_markers() -> None:
    with pytest.raises(SpliceError):
        splice("no markers", {"model": "x = 1"})
    with pytest.raises(SpliceError):
        splice(TEMPLATE + TEMPLATE, {"model": "x = 1"})
