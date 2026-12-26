"""Learner contract. Test labels and other tasks' data are never passed to a learner."""

from typing import Protocol

import numpy as np


class Learner(Protocol):
    def num_params(self) -> int: ...

    def train_task(self, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
        """One epoch over (already shuffled) training data of one task."""
        ...

    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        """Logits of shape (len(x), n_classes)."""
        ...
