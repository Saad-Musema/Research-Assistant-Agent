"""Untrusted side of one (condition, seed) run: `child <run_dir>`.

Runs in the sandbox with the learner in the same process, so nothing here is trusted by the
parent. It never holds test labels: inputs/ has images, training labels and run.json only.
It trains task by task and writes logits for every seen task's test images to outputs/."""

import importlib.util
import json
import os
import random
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from .data import normalize
from .learner import Learner

LearnerFactory = Callable[[dict[str, Any], int, int, int], Learner]
MAX_FAILURE_CHARS = 300


@dataclass
class ChildReport:
    params: int = 0
    failures: list[str] = field(default_factory=list)


def preds_name(after: int, task: int) -> str:
    return f"preds_after_{after}_task_{task}.npy"


def seed_all(seed: int) -> None:
    """Seeds every global RNG a learner may reach; local Generators are seeded by the caller."""
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)


def _size(obj: Any, seen: set[int], depth: int = 0) -> int:
    if depth > 8 or id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool)):
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.size)
    numel = getattr(obj, "numel", None)
    if callable(numel):
        return int(numel())
    params = getattr(obj, "parameters", None)
    if callable(params):
        try:
            return sum(_size(p, seen, depth + 1) for p in params())
        except TypeError:
            pass
    if isinstance(obj, dict):
        return sum(_size(v, seen, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_size(v, seen, depth + 1) for v in obj)
    jax = sys.modules.get("jax")
    if jax is not None:
        leaves = jax.tree_util.tree_leaves(obj)
        if leaves and not (len(leaves) == 1 and leaves[0] is obj):
            return sum(_size(v, seen, depth + 1) for v in leaves)
    size = getattr(obj, "size", None)
    if isinstance(size, int) and hasattr(obj, "shape"):
        return size
    return 0


def count_params(learner: Learner) -> int:
    """Best-effort resource bound: the network's own count plus arrays kept in learner.state."""
    state = getattr(learner, "state", None)
    return int(learner.num_params()) + (_size(state, set()) if isinstance(state, dict) else 0)


def _fail(report: ChildReport, msg: str) -> None:
    msg = msg[:MAX_FAILURE_CHARS]
    if msg not in report.failures:
        report.failures.append(msg)


def train_and_predict(
    learner_factory: LearnerFactory,
    train: Callable[[int], tuple[np.ndarray, np.ndarray]],
    test_x: list[np.ndarray],
    condition: dict[str, Any],
    seed: int,
    *,
    epochs_per_task: int,
    n_classes: int,
    max_params: int,
    emit: Callable[[int, int, np.ndarray], None],
) -> ChildReport:
    """The task loop. predict gets a fresh copy of the test inputs, so in-place edits stay local."""
    seed_all(seed)
    report = ChildReport()
    learner = learner_factory(condition, seed, test_x[0].shape[1], n_classes)
    report.params = count_params(learner)
    if report.params > max_params:
        return report
    rng = np.random.default_rng(seed)
    for i in range(len(test_x)):
        x, y = train(i)
        for _ in range(epochs_per_task):
            idx = rng.permutation(len(x))
            learner.train_task(i, x[idx], y[idx])
        report.params = max(report.params, count_params(learner))
        if report.params > max_params:
            return report
        for j in range(i + 1):
            try:
                out = learner.predict(j, test_x[j].copy())
                emit(i, j, np.asarray(out, dtype=np.float32))
            except Exception as e:  # noqa: BLE001 - learner bugs become data, not crashes
                _fail(report, f"predict raised {type(e).__name__}: {e}")
    return report


def load_learner(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("exp_learner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_meta(out: Path, report: ChildReport) -> None:
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps({"params": report.params, "failures": report.failures}))
    tmp.replace(out / "meta.json")


def main(run_dir: str | Path) -> int:
    run_dir = Path(run_dir)
    inputs, out = run_dir / "inputs", run_dir / "outputs"
    run = json.loads((inputs / "run.json").read_text())
    data = Path(run["data_dir"])
    seed, n_tasks = int(run["seed"]), int(run["n_tasks"])
    x_train = normalize(np.load(data / "x_train.npy", allow_pickle=False))
    x_test = normalize(np.load(data / "x_test.npy", allow_pickle=False))
    tdir = data / f"seed{seed}"

    def arr(name: str) -> np.ndarray:
        return np.load(tdir / name, allow_pickle=False)

    test_x = []
    for i in range(n_tasks):
        t = x_test[arr(f"task{i}_test_rows.npy")][:, arr(f"task{i}_perm.npy")]
        t.setflags(write=False)
        test_x.append(t)

    def train(i: int) -> tuple[np.ndarray, np.ndarray]:
        x = x_train[arr(f"task{i}_train_rows.npy")][:, arr(f"task{i}_perm.npy")]
        return x, arr(f"task{i}_train_y.npy")

    def emit(i: int, j: int, logits: np.ndarray) -> None:
        np.save(out / preds_name(i, j), logits, allow_pickle=False)

    module = load_learner(inputs / "learner.py")
    report = train_and_predict(
        module.build, train, test_x, run["condition"], seed,
        epochs_per_task=int(run["epochs_per_task"]), n_classes=int(run["n_classes"]),
        max_params=int(run["max_params"]), emit=emit,
    )  # fmt: skip
    _write_meta(out, report)
    return 0


def cli(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: experiments_harness.child <run_dir>", file=sys.stderr)
        return 2
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    try:
        return main(args[0])
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(cli())
