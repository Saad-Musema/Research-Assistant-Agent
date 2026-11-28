"""Synthetic MNIST, a numpy-only learner and an unsandboxed child launcher for harness tests."""

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
from experiments_harness.parent import ChildRun

from research_agent.experiments.sandbox import CHILD_BOOT

HARNESS_SRC = Path(__file__).resolve().parents[2] / "experiments_harness" / "src"

CENTROID_LEARNER = '''
import numpy as np


class Centroid:
    """Nearest class centroid fitted on the latest task only, so it forgets old tasks."""

    def __init__(self, condition, seed, input_dim, n_classes):
        self.k = n_classes
        self.c = np.zeros((n_classes, input_dim), dtype=np.float32)
        self.state = {}
        self.only_first = bool(condition.get("params", {}).get("only_first", False))

    def num_params(self):
        return int(self.c.size)

    def train_task(self, task_id, x, y):
        if self.only_first and task_id > 0:
            return
        for c in range(self.k):
            m = y == c
            if m.any():
                self.c[c] = x[m].mean(axis=0)

    def predict(self, task_id, x):
        return -((x[:, None, :] - self.c[None]) ** 2).sum(axis=-1)


def build(condition, seed, input_dim, n_classes):
    return Centroid(condition, seed, input_dim, n_classes)
'''


def synthetic_mnist(path: Path, n_train: int = 400, n_test: int = 200, seed: int = 0) -> Path:
    """Separable digits: class c lights rows 2c and 2c+1, plus noise; real mnist.npz layout."""
    rng = np.random.default_rng(seed)

    def make(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = (np.arange(n) % 10).astype(np.uint8)
        x = rng.integers(0, 60, (n, 28, 28), dtype=np.uint8)
        for c in range(10):
            x[y == c, 2 * c : 2 * c + 2, :] = 255
        return x, y

    x_tr, y_tr = make(n_train)
    x_te, y_te = make(n_test)
    np.savez(path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return path


def make_exp(root: Path, learner: str, *, benchmark: str = "split_mnist", n_tasks: int = 5,
             conditions: list[dict[str, Any]] | None = None, epochs: int = 1) -> Path:  # fmt: skip
    exp = root / "exp"
    exp.mkdir(parents=True)
    (exp / "learner.py").write_text(textwrap.dedent(learner))
    spec = {
        "backend": "torch",
        "benchmark": benchmark,
        "n_tasks": n_tasks,
        "epochs_per_task": epochs,
        "batch_size": 64,
        "conditions": conditions
        or [
            {"name": "base", "params": {}, "is_baseline": True},
            {"name": "var", "params": {"only_first": True}, "is_baseline": False},
        ],
        "primary_metric": "acc",
        "expected_direction": "higher",
        "rationale": "r",
    }
    (exp / "spec.json").write_text(json.dumps(spec))
    return exp


def local_child(run_dir: Path, data_dir: Path, timeout_s: float) -> ChildRun:
    """The real child code without the sandbox: isolates the parent-side guarantees."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", CHILD_BOOT, str(HARNESS_SRC), str(run_dir)],
            cwd=run_dir / "work", capture_output=True, text=True, timeout=timeout_s, check=False,
            env={"PATH": "/usr/bin:/bin", "HOME": str(run_dir / "work")},
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return ChildRun(-9, True, "", time.monotonic() - t0)
    return ChildRun(proc.returncode, False, proc.stderr[-4000:], time.monotonic() - t0)
