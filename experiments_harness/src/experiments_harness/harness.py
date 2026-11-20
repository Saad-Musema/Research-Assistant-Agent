"""Task loop, evaluation and accuracy matrix. Fixed code: the learner cannot change it."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import metrics
from .data import Task
from .learner import Learner

MAX_PARAMS = 1_000_000

LearnerFactory = Callable[[dict[str, Any], int, int, int], Learner]


@dataclass
class Limits:
    max_params: int = MAX_PARAMS


@dataclass
class RunResult:
    acc_matrix: list[list[float]]
    acc: float
    bwt: float
    forgetting: float
    params: int
    seconds: float
    task1_acc_after_task1: float
    check_failures: list[str] = field(default_factory=list)


def _add(failures: list[str], msg: str) -> None:
    if msg not in failures:
        failures.append(msg)


def _evaluate(learner: Learner, task: Task, failures: list[str]) -> float:
    try:
        out = np.asarray(learner.predict(task.task_id, task.x_test), dtype=np.float64)
    except Exception as e:  # noqa: BLE001 - learner bugs become data, not crashes
        _add(failures, f"predict raised {type(e).__name__}: {e}")
        return float("nan")
    want = (len(task.x_test), task.n_classes)
    if out.shape != want:
        _add(failures, f"predict returned shape {out.shape}, expected {want}")
        return float("nan")
    if not np.isfinite(out).all():
        _add(failures, "predict returned non-finite logits")
        return float("nan")
    return float((out.argmax(axis=1) == task.y_test).mean())


def run_condition(
    learner_factory: LearnerFactory,
    tasks: list[Task],
    condition: dict[str, Any],
    seed: int,
    *,
    epochs_per_task: int,
    limits: Limits,
) -> RunResult:
    t0 = time.perf_counter()
    n_tasks = len(tasks)
    learner = learner_factory(condition, seed, tasks[0].x_train.shape[1], tasks[0].n_classes)
    params = int(learner.num_params())
    failures: list[str] = []
    r = np.zeros((n_tasks, n_tasks))
    if params > limits.max_params:
        r[:] = np.nan
    else:
        rng = np.random.default_rng(seed)
        for i, task in enumerate(tasks):
            for _ in range(epochs_per_task):
                idx = rng.permutation(len(task.x_train))
                learner.train_task(task.task_id, task.x_train[idx], task.y_train[idx])
            for j in range(i + 1):
                r[i][j] = _evaluate(learner, tasks[j], failures)
    return RunResult(
        acc_matrix=r.tolist(),
        acc=metrics.acc(r),
        bwt=metrics.bwt(r),
        forgetting=metrics.forgetting(r),
        params=params,
        seconds=time.perf_counter() - t0,
        task1_acc_after_task1=float(r[0][0]),
        check_failures=failures,
    )
