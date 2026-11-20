import pytest

from research_agent.experiments.static_check import static_check

BLOCKED = [
    "import os",
    "from subprocess import run",
    'x = __import__("socket")',
    'import importlib\nimportlib.import_module("x")',
    'f = open("f")',
    'eval("1")',
    'exec("1")',
    'compile("1", "f", "exec")',
    'getattr(__builtins__, "open")',
    "g = globals()",
    "l = locals()",
    "x = (1).__class__.__bases__",
    "x = f.__globals__",
    "x = object.__subclasses__()",
    "x = d.__dict__",
    "from . import sibling",
    "import socket",
]


@pytest.mark.parametrize("src", BLOCKED)
@pytest.mark.parametrize("backend", ["torch", "fabricpc"])
def test_static_check_blocks(src: str, backend: str) -> None:
    assert static_check(src, backend) != []  # type: ignore[arg-type]


def test_backend_imports_are_distinct() -> None:
    assert static_check("import jax", "torch") != []
    assert static_check("import torch", "fabricpc") != []
    assert static_check("import jax", "fabricpc") == []


def test_static_check_allows_backend_code() -> None:
    torch_src = (
        "import math\nimport numpy as np\nfrom dataclasses import dataclass\n"
        "from functools import partial\nfrom typing import Any\n"
        "import torch\nimport torch.nn as nn\nfrom torch.nn import functional as F\n"
        "class M(nn.Module):\n    def forward(self, x):\n        return F.relu(x)\n"
    )
    fab_src = (
        "import numpy as np\nimport jax\nimport jax.numpy as jnp\nimport optax\n"
        "from fabricpc.nodes import Linear\n"
        "def f(x):\n    return jnp.tanh(x)\n"
    )
    assert static_check(torch_src, "torch") == []
    assert static_check(fab_src, "fabricpc") == []


def test_syntax_error_reported() -> None:
    assert static_check("def (:", "torch")


def test_line_cap() -> None:
    ok = "\n".join("x = 1" for _ in range(300))
    assert static_check(ok, "torch") == []
    problems = static_check(ok + "\nx = 2", "torch")
    assert any("300" in p for p in problems)


def test_line_cap_counts_only_agent_regions_when_markers_present() -> None:
    body = "\n".join("x = 1" for _ in range(301))
    src = f"# --- AGENT: model ---\n{body}\n# --- AGENT: model end ---\n"
    assert any("300" in p for p in static_check(src, "torch"))
