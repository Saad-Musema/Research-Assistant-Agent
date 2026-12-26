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
    # frame walks to the caller's locals and globals
    "try:\n    raise ValueError\nexcept ValueError as e:\n    f = e.__traceback__.tb_frame",
    "def g(tb):\n    return tb.tb_frame.f_back.f_locals",
    "def g(f):\n    return f.f_globals",
    "def g(gen):\n    return gen.gi_frame",
    "def g(c):\n    return c.cr_frame",
    "def g(c):\n    return c.ag_frame",
    # private and dunder names
    "x = learner._forward",
    "_secret = 1",
    "def _helper():\n    pass",
    "x = __name__",
    # annotation and type-system evaluation
    "import typing\nx = typing.get_type_hints(f)",
    "from typing import get_type_hints",
    "import typing\nx = typing.ForwardRef('a')",
    "def f(x: \"__import__('os')\") -> None:\n    pass",
    "def f(x) -> 'int':\n    pass",
    "y: 'int' = 1",
    "x = type(()).mro()",
    # native and file access
    "x = np.ctypeslib.ctypes",
    "x = np.load('/data/mnist.npz')['y_test']",
    "np.save('f.npy', x)",
    "x.tofile('numpy.py')",
    "x = np.fromfile('f')",
    "x = np.memmap('f')",
    "np.savez('f', x=x)",
    "x = np.loadtxt('f')",
    "x = np.genfromtxt('f')",
    "x = np.frombuffer(b'x')",
    "torch.save(x, 'f')",
    "x = torch.load('f', weights_only=False)",
    "import torch.utils.cpp_extension",
    "import torch.multiprocessing",
    "x = torch.os",
    "x = torch.sys",
    "x = builtins",
    "raise SystemExit(0)",
    "class E(BaseException):\n    pass",
    # monkeypatching shared modules
    "np.mean = lambda *a, **k: 0.0",
    "import numpy\nnumpy.isfinite = None",
    "torch.nn.functional.cross_entropy = None",
    "del np.asarray",
    "np.random.seed += 1",
    # file and process primitives the denylist used to miss
    "m = np.lib.format.open_memmap('../outputs/p.npy', mode='w+', dtype=np.float32, shape=(2,))",
    "from numpy.lib.format import open_memmap",
    "from numpy import lib as L",
    "import numpy.lib.format as F",
    "x = np.fromregex('/private/etc/hosts', 'x', 'S1')",
    "x = np.lib.format.read_array(f)",
    "x = np.lib.npyio",
    "x = np.DataSource()",
    "import torch.package",
    "from torch import package as pk",
    "x = torch.package.PackageImporter('f')",
    "np.testing.rundocs()",
    "import numpy.f2py",
    "x = torch.utils.data.dataloader.python_multiprocessing",
    "from torch.utils.data import dataloader as d\nx = d.python_multiprocessing",
    "jax.debug.callback(print, 1)",
    "x = jax.pure_callback",
    "import torch.distributed",
    # aliases of modules and template objects
    "m = np\nm.mean = None",
    "import numpy as q\nq.mean = None",
    "from torch import nn as q\nq.Linear.forward = None",
    "L = nn.Linear\nL.forward = None",
    "for m in (np, torch):\n    m.mean = None",
    "def f(m):\n    m.mean = None",
    # monkeypatching template classes and functions
    "TorchLearner.predict = lambda self, t, x: x",
    "type(learner).predict = None",
    "global build",
    "def f():\n    global build\n    build = None",
    "def f():\n    x = 1\n    def g():\n        nonlocal x\n        x = 2",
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


def test_static_check_allows_honest_state_and_throwaway_names() -> None:
    src = (
        "def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:\n"
        "    learner.state['fisher'] = np.zeros(3)\n"
        "    learner.state.setdefault('stored', []).append(task_id)\n"
        "    learner.net.weight = None\n"
        "    for _ in range(2):\n"
        "        print(task_id)\n"
        "    sd = learner.net.state_dict()\n"
        "    learner.net.load_state_dict(sd)\n"
    )
    assert static_check(src, "torch") == []


def test_constructed_objects_may_be_configured() -> None:
    src = (
        "def build_optimizer(condition, net):\n"
        "    opt = torch.optim.SGD(net.parameters(), lr=0.1)\n"
        "    opt.defaults = {}\n"
        "    cfg = {}\n"
        "    return opt\n"
    )
    assert static_check(src, "torch") == []


@pytest.mark.parametrize(
    "region",
    [
        "build = None",
        "def build(condition, seed, input_dim, n_classes):\n    return None",
        "class TorchLearner:\n    pass",
        "torch = None",
        "np, x = None, 1",
    ],
)
def test_regions_cannot_rebind_template_names(region: str) -> None:
    from research_agent.experiments.experimenter import load_skeleton
    from research_agent.experiments.splice import region_bodies, splice

    skel = load_skeleton("torch")
    model = region_bodies(skel)["model"] + "\n\n" + region
    src = splice(skel, {"model": model, "train_task": region_bodies(skel)["train_task"]})
    assert any("template name" in p for p in static_check(src, "torch")), region


def test_default_regions_pass_with_template_context() -> None:
    from research_agent.experiments.experimenter import load_skeleton

    for backend in ("torch", "fabricpc"):
        assert static_check(load_skeleton(backend), backend) == []  # type: ignore[arg-type]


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


def _regions(model: str) -> str:
    from research_agent.experiments.experimenter import load_skeleton
    from research_agent.experiments.splice import splice

    return splice(load_skeleton("torch"), {"model": model})


def test_class_init_call_and_super_init_are_allowed() -> None:
    code = (
        "class Block(torch.nn.Module):\n"
        "    def __init__(self, d):\n"
        "        super().__init__()\n"
        "        self.lin = torch.nn.Linear(d, d)\n"
        "    def __call__(self, x):\n"
        "        return self.lin(x)\n"
    )
    assert not [p for p in static_check(_regions(code), "torch") if "'_'" in p]


def test_reimporting_the_same_template_module_is_allowed() -> None:
    assert not [p for p in static_check(_regions("import torch\n"), "torch") if "rebinding" in p]


@pytest.mark.parametrize(
    "snippet",
    [
        "import numpy as torch\n",
        "def __init__():\n    return 1\n",
        "class A:\n    def __getattr__(self, n):\n        return n\n",
        "x = torch.nn.Module.__init__\n",
        "y = super().__class__\n",
        "class A:\n    def f(self):\n        return super(A, self).__init__()\n",
    ],
)
def test_other_dunders_and_rebinding_still_rejected(snippet: str) -> None:
    assert static_check(_regions(snippet), "torch")
