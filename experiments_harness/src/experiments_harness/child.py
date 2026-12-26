"""Untrusted side of one (condition, seed) run: `child <run_dir>`.

Runs in the sandbox with the learner in the same process, so nothing here is trusted by the
parent. It holds only what the parent has released over the pipe: the current task's training
data and the test images of tasks already trained. Logits go back over the pipe."""

import importlib.util
import os
import random
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import IO, Any

import numpy as np

from . import protocol
from .data import normalize
from .learner import Learner

LearnerFactory = Callable[[dict[str, Any], int, int, int], Learner]
MAX_FAILURE_CHARS = 300
# the parent is trusted; this only bounds a corrupt stream
MAX_RECV_BYTES = 1 << 30


@dataclass
class ChildReport:
    params: int = 0
    failures: list[str] = field(default_factory=list)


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
    test: Callable[[int], np.ndarray],
    condition: dict[str, Any],
    seed: int,
    *,
    n_tasks: int,
    input_dim: int,
    epochs_per_task: int,
    n_classes: int,
    max_params: int,
    emit: Callable[[int, int, np.ndarray], None],
) -> ChildReport:
    """The task loop. predict gets a fresh copy of the test inputs, so in-place edits stay local."""
    seed_all(seed)
    report = ChildReport()
    learner = learner_factory(condition, seed, input_dim, n_classes)
    report.params = count_params(learner)
    if report.params > max_params:
        return report
    rng = np.random.default_rng(seed)
    for i in range(n_tasks):
        x, y = train(i)
        for _ in range(epochs_per_task):
            idx = rng.permutation(len(x))
            learner.train_task(i, x[idx], y[idx])
        report.params = max(report.params, count_params(learner))
        if report.params > max_params:
            return report
        for j in range(i + 1):
            try:
                out = learner.predict(j, test(j).copy())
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


def _protocol_streams() -> tuple[IO[bytes], IO[bytes]]:
    """Moves the pipes off fds 0 and 1, so print() reaches stderr and stdin reads nothing."""
    proto_in = os.fdopen(os.dup(0), "rb")
    proto_out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    return proto_in, proto_out


def _expect(r: IO[bytes], kind: str) -> tuple[dict[str, Any], list[np.ndarray]]:
    header, arrays = protocol.recv(r, MAX_RECV_BYTES)
    if header.get("kind") != kind:
        raise protocol.ProtocolError(f"expected {kind!r}, got {header.get('kind')!r}")
    return header, arrays


def main(run_dir: str | Path) -> int:
    run_dir = Path(run_dir)
    r, w = _protocol_streams()
    run, _ = _expect(r, "init")
    test_cache: dict[int, np.ndarray] = {}

    def train(i: int) -> tuple[np.ndarray, np.ndarray]:
        protocol.send(w, {"kind": "next", "task": i})
        _, (x, y) = _expect(r, "train")
        return normalize(x), y

    def test(j: int) -> np.ndarray:
        if j not in test_cache:
            protocol.send(w, {"kind": "test", "task": j})
            _, (x,) = _expect(r, "test")
            t = normalize(x)
            t.setflags(write=False)
            test_cache[j] = t
        return test_cache[j]

    def emit(i: int, j: int, logits: np.ndarray) -> None:
        protocol.send(w, {"kind": "preds", "after": i, "task": j}, (logits,))

    module = load_learner(run_dir / "inputs" / "learner.py")
    report = train_and_predict(
        module.build, train, test, run["condition"], int(run["seed"]),
        n_tasks=int(run["n_tasks"]), input_dim=int(run["input_dim"]),
        epochs_per_task=int(run["epochs_per_task"]), n_classes=int(run["n_classes"]),
        max_params=int(run["max_params"]), emit=emit,
    )  # fmt: skip
    protocol.send(w, {"kind": "report", "params": report.params, "failures": report.failures})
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
