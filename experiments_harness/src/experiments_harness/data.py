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


@dataclass
class TaskIndex:
    """A task as row selections and a pixel permutation over the shared image arrays."""

    task_id: int
    train_rows: np.ndarray
    y_train: np.ndarray
    test_rows: np.ndarray
    y_test: np.ndarray
    perm: np.ndarray
    n_classes: int

    def materialize(self, x_train: np.ndarray, x_test: np.ndarray) -> Task:
        return Task(
            self.task_id,
            x_train[self.train_rows][:, self.perm],
            self.y_train,
            x_test[self.test_rows][:, self.perm],
            self.y_test,
            self.n_classes,
        )


def normalize(x: np.ndarray) -> np.ndarray:
    """uint8 pixels (n, ...) to float32 (n, 784) in [0, 1]."""
    return (x.reshape(len(x), -1) / 255.0).astype(np.float32)


def load_mnist_raw(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flattened uint8 images and int labels."""
    with np.load(path, allow_pickle=False) as d:
        x_tr, y_tr, x_te, y_te = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    return (
        np.ascontiguousarray(x_tr.reshape(len(x_tr), -1)),
        np.asarray(y_tr),
        np.ascontiguousarray(x_te.reshape(len(x_te), -1)),
        np.asarray(y_te),
    )


def load_mnist(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_tr, y_tr, x_te, y_te = load_mnist_raw(path)
    return normalize(x_tr), y_tr, normalize(x_te), y_te


def split_indices(y_train: np.ndarray, y_test: np.ndarray, input_dim: int, n_tasks: int = 5
                  ) -> list[TaskIndex]:  # fmt: skip
    """Binary tasks (0,1),(2,3),...; labels remapped to {0,1} with a shared 2-way head."""
    ident = np.arange(input_dim)
    out = []
    for i, (a, b) in enumerate(SPLIT_PAIRS[:n_tasks]):
        m_tr, m_te = np.isin(y_train, (a, b)), np.isin(y_test, (a, b))
        out.append(
            TaskIndex(
                i,
                np.flatnonzero(m_tr),
                (y_train[m_tr] == b).astype(np.int32),
                np.flatnonzero(m_te),
                (y_test[m_te] == b).astype(np.int32),
                ident,
                2,
            )
        )
    return out


def permuted_indices(
    y_train: np.ndarray, y_test: np.ndarray, input_dim: int, n_tasks: int, seed: int
) -> list[TaskIndex]:
    """Task 0 is the identity; later tasks use fixed pixel permutations drawn from the seed."""
    rng = np.random.default_rng(seed)
    y_tr, y_te = y_train.astype(np.int32), y_test.astype(np.int32)
    all_tr, all_te = np.arange(len(y_train)), np.arange(len(y_test))
    out = []
    for i in range(n_tasks):
        perm = np.arange(input_dim) if i == 0 else rng.permutation(input_dim)
        out.append(TaskIndex(i, all_tr, y_tr, all_te, y_te, perm, 10))
    return out


def task_indices(
    benchmark: str, y_train: np.ndarray, y_test: np.ndarray, input_dim: int, n_tasks: int,
    seed: int,
) -> list[TaskIndex]:  # fmt: skip
    if benchmark == "split_mnist":
        return split_indices(y_train, y_test, input_dim, n_tasks)
    if benchmark == "permuted_mnist":
        return permuted_indices(y_train, y_test, input_dim, n_tasks, seed)
    raise ValueError(f"unknown benchmark {benchmark!r}")


def split_mnist(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_tasks: int = 5,
) -> list[Task]:
    idx = split_indices(y_train, y_test, x_train.shape[1], n_tasks)
    return [t.materialize(x_train, x_test) for t in idx]


def permuted_mnist(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_tasks: int,
    seed: int,
) -> list[Task]:
    idx = permuted_indices(y_train, y_test, x_train.shape[1], n_tasks, seed)
    return [t.materialize(x_train, x_test) for t in idx]


def make_tasks(
    benchmark: str,
    mnist: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_tasks: int,
    seed: int,
) -> list[Task]:
    x_tr, y_tr, x_te, y_te = mnist
    idx = task_indices(benchmark, y_tr, y_te, x_tr.shape[1], n_tasks, seed)
    return [t.materialize(x_tr, x_te) for t in idx]
