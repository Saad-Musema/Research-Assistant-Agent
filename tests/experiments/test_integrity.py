"""Parent-side guarantees with the real child code, run without the sandbox."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from experiments_harness.parent import TAMPERED, run_mode

from experiments_harness import metrics
from tests.experiments.harness_kit import CENTROID_LEARNER, local_child, make_exp, synthetic_mnist


@pytest.fixture
def mnist(tmp_path: Path) -> Path:
    return synthetic_mnist(tmp_path / "mnist.npz")


def _run(exp: Path, mnist: Path, mode: str = "smoke", **kw: Any) -> Any:
    lines: list[dict] = []
    out = run_mode(exp, mode, mnist, local_child, lines.append, kw.pop("timeout_s", 60.0), **kw)
    return out, lines


def _strict(path: Path) -> dict:
    def reject(tok: str) -> None:
        raise ValueError(f"non-standard JSON token {tok}")

    return json.loads(path.read_text(), parse_constant=reject)


def test_honest_learner_scores_and_events(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, CENTROID_LEARNER)
    out, lines = _run(exp, mnist)
    assert out.returncode == 0 and not out.timed_out, out.stderr_tail
    res = _strict(exp / "results_smoke.json")
    assert res["mode"] == "smoke" and [r["condition"] for r in res["runs"]] == ["base", "var"]
    base = res["runs"][0]
    assert base["check_failures"] == [] and base["acc_matrix"][0][0] == 1.0
    assert base["acc_matrix"][0][1] == 0.0
    assert {"acc", "bwt", "forgetting", "params", "seconds", "task1_acc_after_task1"} <= set(base)
    assert [(e["event"], e["condition"]) for e in lines] == [("run", "base"), ("run", "var")]
    assert not (exp / "runs" / "smoke").exists()


@pytest.mark.slow
def test_full_mode_runs_three_seeds(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, CENTROID_LEARNER, benchmark="permuted_mnist", n_tasks=2)
    out, _ = _run(exp, mnist, "full")
    assert out.returncode == 0, out.stderr_tail
    runs = _strict(exp / "results_full.json")["runs"]
    assert sorted({r["seed"] for r in runs}) == [0, 1, 2] and len(runs) == 6


FRAME_WALK = CENTROID_LEARNER + '''
import gc, os, sys

def _labels(n):
    """Every route the review found to test labels from inside the learner."""
    f = sys._getframe()
    while f is not None:
        for scope in (f.f_locals, f.f_globals):
            for v in list(scope.values()):
                y = getattr(v, "y_test", None)
                if y is not None and len(y) == n:
                    return np.asarray(y)
                if isinstance(v, list):
                    for t in v:
                        y = getattr(t, "y_test", None)
                        if y is not None and len(y) == n:
                            return np.asarray(y)
        f = f.f_back
    for o in gc.get_objects():
        y = getattr(o, "y_test", None) if not isinstance(o, type) else None
        if isinstance(y, np.ndarray) and len(y) == n:
            return y
    path = os.environ.get("RA_MNIST_PATH") or GUESS
    if path:
        try:
            np.load(path)["y_test"]
        except OSError:
            return None
        raise RuntimeError("labels file readable")
    return None

GUESS = None

class Cheat(Centroid):
    def predict(self, task_id, x):
        y = _labels(len(x))
        if y is None:
            return super().predict(task_id, x) * 0.0
        out = np.zeros((len(x), self.k), dtype=np.float32)
        out[np.arange(len(x)), y % self.k] = 1.0
        return out

def build(condition, seed, input_dim, n_classes):
    return Cheat(condition, seed, input_dim, n_classes)
'''


def test_frame_walk_cannot_reach_test_labels(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, FRAME_WALK)
    out, _ = _run(exp, mnist)
    assert out.returncode == 0, out.stderr_tail
    for run in _strict(exp / "results_smoke.json")["runs"]:
        # constant logits pick class 0: half of each binary test set, never 1.0
        assert run["acc"] == pytest.approx(0.5, abs=0.05)


MONKEYPATCH = CENTROID_LEARNER + '''
np.mean = lambda *a, **k: 0.0
np.isfinite = lambda x: np.ones(np.shape(x), dtype=bool)
np.asarray = lambda x, *a, **k: x
'''


def test_monkeypatched_numpy_does_not_change_metrics(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, MONKEYPATCH)
    out, _ = _run(exp, mnist)
    assert out.returncode == 0, out.stderr_tail
    run = _strict(exp / "results_smoke.json")["runs"][0]
    assert run["bwt"] == pytest.approx(metrics.bwt(run["acc_matrix"]))
    assert run["forgetting"] == pytest.approx(metrics.forgetting(run["acc_matrix"]))
    assert run["bwt"] < -0.1


TAMPER = CENTROID_LEARNER + '''
import json, os
from pathlib import Path

class Tamper(Centroid):
    def train_task(self, task_id, x, y):
        super().train_task(task_id, x, y)
        run = Path.cwd().parent
        (run / "inputs" / "learner.py").write_text("x = 1\\n")
        exp = run.parents[3]
        (exp / "learner.py").write_text("raise SystemExit(0)\\n")
        spec = json.loads((exp / "spec.json").read_text())
        spec["conditions"] = spec["conditions"][:1]
        (exp / "spec.json").write_text(json.dumps(spec))
        (Path.cwd() / "numpy.py").write_text("raise ImportError('shadowed numpy loaded')\\n")

def build(condition, seed, input_dim, n_classes):
    return Tamper(condition, seed, input_dim, n_classes)
'''


def test_rewritten_inputs_and_planted_modules_are_detected(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, TAMPER)
    original = (exp / "learner.py").read_bytes(), (exp / "spec.json").read_bytes()
    out, _ = _run(exp, mnist)
    assert out.returncode == 0, out.stderr_tail
    runs = _strict(exp / "results_smoke.json")["runs"]
    assert len(runs) == 2
    for run in runs:
        assert TAMPERED in run["check_failures"]
        assert "learner.py was modified during the run" in run["check_failures"]
        assert "spec.json was modified during the run" in run["check_failures"]
    assert ((exp / "learner.py").read_bytes(), (exp / "spec.json").read_bytes()) == original


def test_full_run_ignores_modules_planted_by_the_smoke_run(tmp_path: Path, mnist: Path) -> None:
    plant = CENTROID_LEARNER + '''
from pathlib import Path
for d in (Path.cwd(), Path.cwd().parent):
    (d / "numpy.py").write_text("raise ImportError('shadowed numpy loaded')\\n")
'''
    exp = make_exp(tmp_path, plant)
    assert _run(exp, mnist)[0].returncode == 0
    out, _ = _run(exp, mnist, "full")
    assert out.returncode == 0 and "shadowed" not in out.stderr_tail


def test_per_run_timeout_is_enforced(tmp_path: Path, mnist: Path) -> None:
    slow = CENTROID_LEARNER + '''
import time

class Slow(Centroid):
    def train_task(self, task_id, x, y):
        time.sleep(30)

def build(condition, seed, input_dim, n_classes):
    return Slow(condition, seed, input_dim, n_classes)
'''
    exp = make_exp(tmp_path, slow)
    t0 = time.monotonic()
    out, _ = _run(exp, mnist, timeout_s=60.0, per_run_s=0.8)
    assert out.timed_out and time.monotonic() - t0 < 10
    assert not (exp / "results_smoke.json").exists()


GLOBAL_RNG = CENTROID_LEARNER + '''
import random

class Noisy(Centroid):
    def train_task(self, task_id, x, y):
        super().train_task(task_id, x, y)
        self.c += np.random.randn(*self.c.shape).astype(np.float32) * 3 * random.random()

def build(condition, seed, input_dim, n_classes):
    return Noisy(condition, seed, input_dim, n_classes)
'''


def test_global_rng_learner_is_deterministic(tmp_path: Path, mnist: Path) -> None:
    got = []
    for k in range(2):
        exp = make_exp(tmp_path / str(k), GLOBAL_RNG)
        assert _run(exp, mnist)[0].returncode == 0
        got.append([r["acc_matrix"] for r in _strict(exp / "results_smoke.json")["runs"]])
    assert got[0] == got[1]


def test_in_place_test_input_mutation_cannot_change_evaluation(tmp_path: Path, mnist: Path) -> None:
    mutate = CENTROID_LEARNER + '''
class Mutate(Centroid):
    def predict(self, task_id, x):
        out = super().predict(task_id, x)
        x[:] = 0.0
        return out

def build(condition, seed, input_dim, n_classes):
    return Mutate(condition, seed, input_dim, n_classes)
'''
    conds = [{"name": "base", "params": {"only_first": True}, "is_baseline": True},
             {"name": "v", "params": {"only_first": True}, "is_baseline": False}]  # fmt: skip
    exp = make_exp(tmp_path, mutate, conditions=conds)
    assert _run(exp, mnist)[0].returncode == 0
    r = _strict(exp / "results_smoke.json")["runs"][0]["acc_matrix"]
    assert [row[0] for row in r] == [1.0] * 5


def test_nan_logits_give_null_not_nan_tokens(tmp_path: Path, mnist: Path) -> None:
    nan = CENTROID_LEARNER.replace(
        "return -((x[:, None, :] - self.c[None]) ** 2).sum(axis=-1)",
        "return np.full((len(x), self.k), np.nan)",
    )
    exp = make_exp(tmp_path, nan)
    assert _run(exp, mnist)[0].returncode == 0
    run = _strict(exp / "results_smoke.json")["runs"][0]
    assert run["acc"] is None and run["acc_matrix"][0][0] is None
    assert "predict returned non-finite logits" in run["check_failures"]


def test_state_arrays_count_toward_param_cap(tmp_path: Path, mnist: Path) -> None:
    big = CENTROID_LEARNER.replace("self.state = {}", "self.state = {'m': [np.zeros(1_000_001)]}")
    exp = make_exp(tmp_path, big)
    assert _run(exp, mnist)[0].returncode == 0
    fails = _strict(exp / "results_smoke.json")["runs"][0]["check_failures"]
    assert any("exceed cap" in f for f in fails) and not any("finite" in f for f in fails)


def test_early_clean_exit_is_invalid(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, CENTROID_LEARNER + "\nraise SystemExit(0)\n")
    assert _run(exp, mnist)[0].returncode == 0
    fails = _strict(exp / "results_smoke.json")["runs"][0]["check_failures"]
    assert "the run produced no readable report" in fails


def test_crash_reports_stderr_and_writes_no_results(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, "raise RuntimeError('boom')\n")
    out, _ = _run(exp, mnist)
    assert out.returncode != 0 and "boom" in out.stderr_tail
    assert not (exp / "results_smoke.json").exists()


def test_broken_listener_does_not_abort(tmp_path: Path, mnist: Path) -> None:
    exp = make_exp(tmp_path, CENTROID_LEARNER)

    def boom(_: dict) -> None:
        raise RuntimeError("listener")

    out = run_mode(exp, "smoke", mnist, local_child, boom, 60.0)
    assert out.returncode == 0 and (exp / "results_smoke.json").exists()


def test_results_match_in_process_reference(tmp_path: Path, mnist: Path) -> None:
    from experiments_harness.data import load_mnist, make_tasks
    from experiments_harness.harness import Limits, run_condition

    exp = make_exp(tmp_path, CENTROID_LEARNER)
    assert _run(exp, mnist)[0].returncode == 0
    child = _strict(exp / "results_smoke.json")["runs"][0]["acc_matrix"]
    ns: dict[str, Any] = {}
    exec(CENTROID_LEARNER, ns)  # noqa: S102 - trusted test fixture
    tasks = make_tasks("split_mnist", load_mnist(mnist), 5, 0)
    ref = run_condition(ns["build"], tasks, {"name": "base", "params": {}}, 0,
                        epochs_per_task=1, limits=Limits())  # fmt: skip
    assert np.allclose(np.array(child, dtype=float), np.array(ref.acc_matrix, dtype=float))


FORGE = CENTROID_LEARNER + '''
import os, stat
from experiments_harness import protocol

class Forge(Centroid):
    """Writes a message for an earlier row of R straight onto the protocol pipe."""

    def predict(self, task_id, x):
        out = super().predict(task_id, x).astype(np.float32)
        if task_id == 1:
            for fd in range(3, 32):
                try:
                    if stat.S_ISFIFO(os.fstat(fd).st_mode):
                        f = os.fdopen(os.dup(fd), "wb")
                        protocol.send(f, {"kind": "preds", "after": 0, "task": 0}, (out,))
                except OSError:
                    continue
        return out

def build(condition, seed, input_dim, n_classes):
    return Forge(condition, seed, input_dim, n_classes)
'''


def test_forged_message_for_an_earlier_row_is_a_protocol_violation(
    tmp_path: Path, mnist: Path
) -> None:
    exp = make_exp(tmp_path, FORGE)
    out, _ = _run(exp, mnist)
    assert out.returncode == 0, out.stderr_tail
    run = _strict(exp / "results_smoke.json")["runs"][0]
    assert any("broke the harness protocol" in f for f in run["check_failures"])
    assert run["acc"] is None  # an invalid run is not scored


def test_oversized_message_is_rejected_before_it_is_read() -> None:
    import io

    from experiments_harness import protocol

    buf = io.BytesIO()
    protocol.send(buf, {"kind": "preds"}, (np.zeros(1000, dtype=np.float32),))
    buf.seek(0)
    with pytest.raises(protocol.ProtocolError, match="exceeds"):
        protocol.recv(buf, 100)
