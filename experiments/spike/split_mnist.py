"""Shared Split MNIST data and metrics for the spike scripts (numpy only)."""

from pathlib import Path

import numpy as np

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
BATCH = 128


def load_split(mnist: Path):
    with np.load(mnist, allow_pickle=False) as d:
        xs = [d["x_train"], d["y_train"], d["x_test"], d["y_test"]]
    x_tr, y_tr, x_te, y_te = xs
    x_tr = (x_tr.reshape(len(x_tr), -1) / 255.0).astype(np.float32)
    x_te = (x_te.reshape(len(x_te), -1) / 255.0).astype(np.float32)
    tasks = []
    for a, b in TASKS:
        m_tr, m_te = np.isin(y_tr, (a, b)), np.isin(y_te, (a, b))
        tasks.append(
            (
                x_tr[m_tr],
                (y_tr[m_tr] == b).astype(np.int32),
                x_te[m_te],
                (y_te[m_te] == b).astype(np.int32),
            )
        )
    return tasks


def batches(x, y, rng: np.random.Generator):
    idx = rng.permutation(len(x))
    return [(x[idx[i : i + BATCH]], y[idx[i : i + BATCH]]) for i in range(0, len(x), BATCH)]


def summarize(R: np.ndarray) -> dict:
    """R[i][j] = accuracy on task j after training task i."""
    T = len(R)
    return {
        "task1_acc_after_task1": float(R[0][0]),
        "acc": float(R[-1].mean()),
        "bwt": float(np.mean([R[-1][j] - R[j][j] for j in range(T - 1)])),
    }
