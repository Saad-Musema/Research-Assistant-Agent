from typing import Any

import numpy as np
from experiments_harness.checks import run_checks
from experiments_harness.data import Task
from experiments_harness.harness import Limits, RunResult, run_condition

COND = {"name": "base", "params": {}, "is_baseline": True}


def _split(rng: np.random.Generator, m: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.random((m, d)).astype(np.float32), (np.arange(m) % 2).astype(np.int32)


def _tasks(n: int = 3, per: int = 40, d: int = 6, seed: int = 0) -> list[Task]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        xa, ya = _split(rng, per, d)
        xb, yb = _split(rng, per // 2, d)
        out.append(Task(i, xa, ya, xb, yb, 2))
    return out


class Spy:
    """Predicts class 1 always; records everything it is given."""

    def __init__(self, bad_shape: bool = False, nan: bool = False) -> None:
        self.trained: list[int] = []
        self.seen: list[tuple[np.ndarray, np.ndarray]] = []
        self.predicted: list[int] = []
        self.bad_shape, self.nan = bad_shape, nan

    def num_params(self) -> int:
        return 10

    def train_task(self, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
        self.trained.append(task_id)
        self.seen.append((x.copy(), y.copy()))

    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        self.predicted.append(task_id)
        if self.bad_shape:
            return np.zeros((len(x),))
        out = np.zeros((len(x), 2), dtype=np.float32)
        out[:, 1] = 1.0
        if self.nan:
            out[:] = np.nan
        return out


def _factory(spy: Spy) -> Any:
    return lambda condition, seed, input_dim, n_classes: spy


def test_harness_never_passes_test_labels():
    # equal train/test sizes so a shape guard cannot make the comparison vacuous
    rng = np.random.default_rng(0)
    tasks = []
    for i in range(3):
        x, y = _split(rng, 20, 6)
        xt, _ = _split(rng, 20, 6)
        tasks.append(Task(i, x, y, xt, np.full(20, 7 + i, dtype=np.int32), 2))
    spy = Spy()
    run_condition(_factory(spy), tasks, COND, 0, epochs_per_task=2, limits=Limits())
    assert spy.seen
    for x, y in spy.seen:
        for t in tasks:
            assert x.shape == t.x_test.shape and not np.array_equal(np.sort(x, 0), np.sort(t.x_test, 0))
            assert not np.shares_memory(x, t.x_test) and not np.shares_memory(y, t.y_test)
            assert not np.array_equal(np.sort(y), np.sort(t.y_test))


class Mutator(Spy):
    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        out = np.stack([x[:, 0], 1 - x[:, 0]], axis=1).astype(np.float32)
        x[:] = 0.0
        return out


def test_in_place_mutation_of_test_inputs_stays_local():
    tasks = _tasks()
    before = [t.x_test.copy() for t in tasks]
    res = run_condition(_factory(Mutator()), tasks, COND, 0, epochs_per_task=1, limits=Limits())
    assert all(np.array_equal(b, t.x_test) for b, t in zip(before, tasks))
    assert res.acc_matrix[1][0] == res.acc_matrix[0][0] == res.acc_matrix[2][0]


class GlobalRng(Spy):
    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        return np.random.randn(len(x), 2)


def test_global_numpy_rng_is_seeded_per_run():
    a = run_condition(_factory(GlobalRng()), _tasks(), COND, 4, epochs_per_task=1, limits=Limits())
    b = run_condition(_factory(GlobalRng()), _tasks(), COND, 4, epochs_per_task=1, limits=Limits())
    assert a.acc_matrix == b.acc_matrix


def test_harness_trains_tasks_in_order():
    spy = Spy()
    res = run_condition(_factory(spy), _tasks(), COND, 0, epochs_per_task=2, limits=Limits())
    assert spy.trained == [0, 0, 1, 1, 2, 2]
    assert res.acc_matrix[0][1] == 0.0 and res.acc_matrix[1][2] == 0.0
    assert res.acc_matrix[2][0] == 0.5 and res.check_failures == []
    assert spy.predicted == [0, 0, 1, 0, 1, 2]


def test_shuffle_is_seeded_and_epochwise():
    runs = []
    for seed in (0, 0, 1):
        spy = Spy()
        run_condition(_factory(spy), _tasks(1), COND, seed, epochs_per_task=2, limits=Limits())
        runs.append(spy.seen)
    assert np.array_equal(runs[0][0][0], runs[1][0][0])
    assert not np.array_equal(runs[0][0][0], runs[0][1][0])
    assert not np.array_equal(runs[0][0][0], runs[2][0][0])


def test_predict_bad_shape_reported_as_check_failure():
    spy = Spy(bad_shape=True)
    res = run_condition(_factory(spy), _tasks(), COND, 0, epochs_per_task=1, limits=Limits())
    assert any("predict" in f and "shape" in f for f in res.check_failures)


def test_nan_metric_is_check_failure():
    spy = Spy(nan=True)
    res = run_condition(_factory(spy), _tasks(), COND, 0, epochs_per_task=1, limits=Limits())
    fails = res.check_failures + run_checks(res, COND, "split_mnist", smoke=False)
    assert any("finite" in f for f in fails)


def _result(**kw: Any) -> RunResult:
    base: dict[str, Any] = {
        "acc_matrix": [[0.9, 0.0], [0.8, 0.9]],
        "acc": 0.85,
        "bwt": -0.1,
        "forgetting": 0.1,
        "params": 100,
        "seconds": 1.0,
        "task1_acc_after_task1": 0.9,
        "check_failures": [],
    }
    base.update(kw)
    return RunResult(**base)


def test_run_checks_floors():
    var = {"name": "v", "params": {}, "is_baseline": False}
    assert run_checks(_result(), COND, "split_mnist", smoke=True) == []
    f = run_checks(_result(task1_acc_after_task1=0.8), COND, "split_mnist", smoke=True)
    assert len(f) == 1 and "0.85" in f[0]
    assert run_checks(_result(task1_acc_after_task1=0.8), COND, "split_mnist", smoke=False) == []
    assert run_checks(_result(task1_acc_after_task1=0.82), COND, "permuted_mnist", smoke=True) == []
    f = run_checks(_result(task1_acc_after_task1=0.5), var, "split_mnist", smoke=True)
    assert len(f) == 1 and "0.55" in f[0]
    assert run_checks(_result(task1_acc_after_task1=0.6), var, "split_mnist", smoke=True) == []
    f = run_checks(_result(task1_acc_after_task1=0.1), var, "permuted_mnist", smoke=True)
    assert len(f) == 1 and "0.15" in f[0]


def test_run_checks_param_cap_and_range():
    f = run_checks(_result(params=1_000_001), COND, "split_mnist", smoke=False)
    assert any("1000000" in x for x in f)
    f = run_checks(_result(acc=1.5), COND, "split_mnist", smoke=False)
    assert any("acc" in x for x in f)
    f = run_checks(_result(bwt=float("nan")), COND, "split_mnist", smoke=False)
    assert any("bwt" in x and "finite" in x for x in f)


def test_param_cap_failure_is_not_repeated_as_range_failures():
    nan = float("nan")
    f = run_checks(_result(params=2_000_000, acc_matrix=[[None, 0.0], [None, None]], acc=nan,
                           bwt=nan, forgetting=nan), COND, "split_mnist", smoke=True)
    assert len(f) == 1 and "exceed cap" in f[0]


def test_slow_run_and_nan_task1_are_check_failures():
    f = run_checks(_result(seconds=301.0), COND, "split_mnist", smoke=False)
    assert any("300" in x for x in f)
    f = run_checks(_result(task1_acc_after_task1=float("nan")), COND, "split_mnist", smoke=True)
    assert any("task-1" in x and "finite" in x for x in f)
