"""Evaluation and the accuracy matrix: trusted code that holds the test labels.

`evaluate` turns a learner's test-set logits into R and the metrics. In production the logits come
from a sandboxed child process (see parent.py); `run_condition` runs the same task loop in-process
for tests and development only, where the learner shares a process with the labels."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import metrics
from .child import LearnerFactory, train_and_predict
from .data import Task

MAX_PARAMS = 1_000_000

Preds = Callable[[int, int], np.ndarray | str]


@dataclass
class Limits:
    max_params: int = MAX_PARAMS


@dataclass
class RunResult:
    # cells j > i are never evaluated and hold 0.0; None marks a non-finite evaluated cell
    acc_matrix: list[list[float | None]]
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


def _accuracy(out: np.ndarray | str, y: np.ndarray, n_classes: int, failures: list[str]) -> float:
    if isinstance(out, str):
        _add(failures, out)
        return math.nan
    want = (len(y), n_classes)
    if out.shape != want:
        _add(failures, f"predict returned shape {out.shape}, expected {want}")
        return math.nan
    if not np.issubdtype(out.dtype, np.floating) or not np.isfinite(out).all():
        _add(failures, "predict returned non-finite logits")
        return math.nan
    return float((out.argmax(axis=1) == y).mean())


def evaluate(
    preds: Preds,
    y_test: list[np.ndarray],
    n_classes: int,
    *,
    params: int,
    seconds: float,
    failures: list[str],
    max_params: int = MAX_PARAMS,
) -> RunResult:
    """R[i][j] from preds(i, j) (logits, or a failure message when they are missing)."""
    n = len(y_test)
    failures = list(failures)
    r = np.full((n, n), np.nan)
    if params <= max_params:
        for i in range(n):
            for j in range(i + 1):
                r[i][j] = _accuracy(preds(i, j), y_test[j], n_classes, failures)
    matrix: list[list[float | None]] = [
        [(float(v) if math.isfinite(v) else None) if j <= i else 0.0 for j, v in enumerate(row)]
        for i, row in enumerate(r)
    ]
    return RunResult(
        acc_matrix=matrix,
        acc=metrics.acc(r),
        bwt=metrics.bwt(r),
        forgetting=metrics.forgetting(r),
        params=params,
        seconds=seconds,
        task1_acc_after_task1=float(r[0][0]),
        check_failures=failures,
    )


def run_condition(
    learner_factory: LearnerFactory,
    tasks: list[Task],
    condition: dict[str, Any],
    seed: int,
    *,
    epochs_per_task: int,
    limits: Limits,
) -> RunResult:
    """In-process run for tests and development: not isolated from the labels in `tasks`."""
    t0 = time.perf_counter()
    got: dict[tuple[int, int], np.ndarray] = {}
    test_x = [t.x_test.copy() for t in tasks]
    for x in test_x:
        x.setflags(write=False)

    def emit(i: int, j: int, logits: np.ndarray) -> None:
        got[(i, j)] = logits

    report = train_and_predict(
        learner_factory, lambda i: (tasks[i].x_train, tasks[i].y_train), test_x.__getitem__,
        condition, seed, n_tasks=len(tasks), input_dim=test_x[0].shape[1],
        epochs_per_task=epochs_per_task, n_classes=tasks[0].n_classes,
        max_params=limits.max_params, emit=emit,
    )  # fmt: skip

    def preds(i: int, j: int) -> np.ndarray | str:
        return got.get((i, j), "no predictions were produced")

    return evaluate(
        preds, [t.y_test for t in tasks], tasks[0].n_classes, params=report.params,
        seconds=time.perf_counter() - t0, failures=report.failures, max_params=limits.max_params,
    )  # fmt: skip
