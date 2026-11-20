"""PyTorch learner skeleton. Only the two AGENT regions may be changed."""

import math  # noqa: F401
from typing import Any

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


# --- AGENT: model ---
def build_net(condition: dict[str, Any], input_dim: int, n_classes: int) -> nn.Module:
    hidden = int(condition.get("params", {}).get("hidden", 256))
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def build_optimizer(condition: dict[str, Any], net: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(net.parameters(), lr=float(condition.get("params", {}).get("lr", 1e-3)))


# --- AGENT: model end ---


# --- AGENT: train_task ---
def train_epoch(learner: "TorchLearner", task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y). Extra state may be kept in learner.state."""
    for i in range(0, len(x), learner.batch_size):
        bx = torch.from_numpy(x[i : i + learner.batch_size])
        by = torch.from_numpy(y[i : i + learner.batch_size]).long()
        learner.opt.zero_grad()
        nn.functional.cross_entropy(learner.net(bx), by).backward()
        learner.opt.step()


# --- AGENT: train_task end ---


class TorchLearner:
    def __init__(self, condition: dict[str, Any], seed: int, input_dim: int, n_classes: int):
        torch.manual_seed(seed)
        self.condition = condition
        self.batch_size = int(condition.get("batch_size", 128))
        self.state: dict[str, Any] = {}
        self.net = build_net(condition, input_dim, n_classes)
        self.opt = build_optimizer(condition, self.net)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def train_task(self, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
        self.net.train()
        train_epoch(self, task_id, x, y)

    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.from_numpy(x)).numpy()


def build(condition: dict[str, Any], seed: int, input_dim: int, n_classes: int) -> TorchLearner:
    return TorchLearner(condition, seed, input_dim, n_classes)
