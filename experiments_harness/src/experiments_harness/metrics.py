"""Continual-learning metrics over R[i][j] = test accuracy on task j after training task i."""

from collections.abc import Sequence

import numpy as np

Matrix = Sequence[Sequence[float]] | np.ndarray


def _arr(r: Matrix) -> np.ndarray:
    return np.asarray(r, dtype=np.float64)


def acc(r: Matrix) -> float:
    """ACC = (1/T) sum_j R[T][j]."""
    a = _arr(r)
    return float(a[-1].mean())


def bwt(r: Matrix) -> float:
    """BWT = (1/(T-1)) sum_{j<T} (R[T][j] - R[j][j]); Eq. 3, Lopez-Paz & Ranzato 2017."""
    a = _arr(r)
    t = len(a)
    if t < 2:
        return 0.0
    return float(np.mean([a[-1][j] - a[j][j] for j in range(t - 1)]))


def forgetting(r: Matrix) -> float:
    """Mean over j<T of max_{j<=l<T} R[l][j] - R[T][j]; rows l<j were never evaluated on task j."""
    a = _arr(r)
    t = len(a)
    if t < 2:
        return 0.0
    return float(np.mean([a[j : t - 1, j].max() - a[-1][j] for j in range(t - 1)]))
