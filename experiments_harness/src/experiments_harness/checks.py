"""Sanity checks on a finished run. Failures make the experiment invalid, never a crash."""

import math
from typing import Any

from .harness import MAX_PARAMS, RunResult

BASELINE_FLOOR = {"split_mnist": 0.85, "permuted_mnist": 0.80}
CHANCE_FLOOR = {"split_mnist": 0.55, "permuted_mnist": 0.15}


def _finite(name: str, v: float, lo: float, hi: float, out: list[str]) -> None:
    if not math.isfinite(v):
        out.append(f"{name} is not finite")
    elif not lo <= v <= hi:
        out.append(f"{name}={v:.4f} outside [{lo}, {hi}]")


def run_checks(
    result: RunResult, condition: dict[str, Any], benchmark: str, smoke: bool
) -> list[str]:
    out: list[str] = []
    if result.params > MAX_PARAMS:
        out.append(f"params {result.params} exceed cap {MAX_PARAMS}")
    for i, row in enumerate(result.acc_matrix):
        for j, v in enumerate(row[: i + 1]):
            _finite(f"acc_matrix[{i}][{j}]", v, 0.0, 1.0, out)
    _finite("acc", result.acc, 0.0, 1.0, out)
    _finite("bwt", result.bwt, -1.0, 1.0, out)
    _finite("forgetting", result.forgetting, -1.0, 1.0, out)
    if smoke and math.isfinite(result.task1_acc_after_task1):
        t1 = result.task1_acc_after_task1
        if condition.get("is_baseline"):
            floor = BASELINE_FLOOR[benchmark]
            if t1 < floor:
                out.append(f"baseline task-1 accuracy {t1:.3f} below floor {floor}")
        elif t1 <= CHANCE_FLOOR[benchmark]:
            out.append(f"variant task-1 accuracy {t1:.3f} not above chance floor "
                       f"{CHANCE_FLOOR[benchmark]}")
    return out
