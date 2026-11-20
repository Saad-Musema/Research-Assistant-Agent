"""MNIST loading and the two continual-learning benchmarks (numpy only)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLIT_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
INPUT_DIM = 784


@dataclass
class Task:
    task_id: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_classes: int


def load_mnist(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        x_tr, y_tr, x_te, y_te = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    x_tr = (x_tr.reshape(len(x_tr), -1) / 255.0).astype(np.float32)
    x_te = (x_te.reshape(len(x_te), -1) / 255.0).astype(np.float32)
    return x_tr, np.asarray(y_tr), x_te, np.asarray(y_te)


def split_mnist(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_tasks: int = 5,
) -> list[Task]:
    """Binary tasks (0,1),(2,3),...; labels remapped to {0,1} with a shared 2-way head."""
    tasks = []
    for i, (a, b) in enumerate(SPLIT_PAIRS[:n_tasks]):
        m_tr, m_te = np.isin(y_train, (a, b)), np.isin(y_test, (a, b))
        tasks.append(
            Task(
                i,
                x_train[m_tr],
                (y_train[m_tr] == b).astype(np.int32),
                x_test[m_te],
                (y_test[m_te] == b).astype(np.int32),
                2,
            )
        )
    return tasks


def permuted_mnist(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_tasks: int,
    seed: int,
) -> list[Task]:
    """Task 0 is the identity; later tasks use fixed pixel permutations drawn from the seed."""
    rng = np.random.default_rng(seed)
    y_tr, y_te = y_train.astype(np.int32), y_test.astype(np.int32)
    tasks = []
    for i in range(n_tasks):
        perm = np.arange(x_train.shape[1]) if i == 0 else rng.permutation(x_train.shape[1])
        tasks.append(Task(i, x_train[:, perm], y_tr, x_test[:, perm], y_te, 10))
    return tasks


def make_tasks(
    benchmark: str,
    mnist: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_tasks: int,
    seed: int,
) -> list[Task]:
    if benchmark == "split_mnist":
        return split_mnist(*mnist, n_tasks=n_tasks)
    if benchmark == "permuted_mnist":
        return permuted_mnist(*mnist, n_tasks=n_tasks, seed=seed)
    raise ValueError(f"unknown benchmark {benchmark!r}")
