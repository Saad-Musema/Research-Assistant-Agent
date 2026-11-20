import importlib.util
from pathlib import Path

import pytest
from experiments_harness.checks import run_checks
from experiments_harness.data import load_mnist, split_mnist
from experiments_harness.harness import Limits, run_condition

SKELETONS = Path(__file__).resolve().parents[1] / "src" / "experiments_harness" / "skeletons"

MARKERS = [
    "# --- AGENT: model ---",
    "# --- AGENT: model end ---",
    "# --- AGENT: train_task ---",
    "# --- AGENT: train_task end ---",
]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"skel_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["torch_skeleton.py", "fabricpc_skeleton.py"])
def test_markers_present_once_in_order(name):
    lines = [ln.strip() for ln in (SKELETONS / name).read_text().splitlines()]
    pos = [lines.index(m) for m in MARKERS]
    assert pos == sorted(pos) and all(lines.count(m) == 1 for m in MARKERS)


@pytest.mark.parametrize(
    "name,backend", [("torch_skeleton.py", "torch"), ("fabricpc_skeleton.py", "fabricpc")]
)
def test_skeleton_runs_end_to_end_and_learns(name, backend, mnist_subset):
    pytest.importorskip(backend)
    mod = _load(SKELETONS / name)
    tasks = split_mnist(*load_mnist(mnist_subset), n_tasks=2)
    cond = {"name": "base", "params": {}, "is_baseline": True, "batch_size": 64}
    res = run_condition(mod.build, tasks, cond, 0, epochs_per_task=1, limits=Limits())
    assert res.check_failures == []
    assert res.params == 784 * 256 + 256 + 256 * 2 + 2
    assert res.task1_acc_after_task1 > 0.85
    assert run_checks(res, cond, "split_mnist", smoke=True) == []
    assert res.acc_matrix[0][1] == 0.0


@pytest.mark.parametrize(
    "name,backend", [("torch_skeleton.py", "torch"), ("fabricpc_skeleton.py", "fabricpc")]
)
def test_skeleton_is_seeded(name, backend, mnist_subset):
    pytest.importorskip(backend)
    mod = _load(SKELETONS / name)
    tasks = split_mnist(*load_mnist(mnist_subset), n_tasks=2)
    cond = {"name": "base", "params": {"hidden": 16}, "is_baseline": True, "batch_size": 64}
    a = run_condition(mod.build, tasks, cond, 3, epochs_per_task=1, limits=Limits())
    b = run_condition(mod.build, tasks, cond, 3, epochs_per_task=1, limits=Limits())
    assert a.acc_matrix == b.acc_matrix
