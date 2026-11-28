"""Trusted orchestration of a smoke or full run; runs in the app process, never in the sandbox.

For each (condition, seed) it writes label-free inputs, launches one untrusted child, checks that
the inputs are unchanged, and scores the child's logits against test labels only it holds.
Everything the child writes or prints is treated as untrusted data."""

import hashlib
import json
import math
import os
import shutil
import stat
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .checks import MAX_RUN_S, run_checks
from .child import preds_name
from .data import TaskIndex, load_mnist_raw, task_indices
from .harness import MAX_PARAMS, evaluate

FULL_SEEDS = (0, 1, 2)
SMOKE_SEEDS = (0,)
PER_RUN_S = {"smoke": 60.0, "full": MAX_RUN_S}
MAX_TOTAL_S = 900.0
MAX_META_BYTES = 64_000
MAX_CHILD_FAILURES = 20
MAX_FAILURE_CHARS = 300
TAMPERED = "run inputs were modified during the run"


@dataclass(frozen=True)
class ChildRun:
    returncode: int
    timed_out: bool
    stderr_tail: str
    seconds: float


# (run_dir, data_dir, timeout_s) -> ChildRun; the launcher owns isolation and killing.
ChildLauncher = Callable[[Path, Path, float], ChildRun]


@dataclass(frozen=True)
class ModeOutcome:
    returncode: int
    timed_out: bool
    stderr_tail: str
    seconds: float
    results: dict[str, Any] | None


def tree_hash(root: Path) -> str:
    """Digest of every path, link target and file content under root."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        st = os.lstat(p)
        h.update(str(p.relative_to(root)).encode() + b"\0")
        if stat.S_ISLNK(st.st_mode):
            h.update(b"L" + os.readlink(p).encode())
        elif stat.S_ISREG(st.st_mode):
            with p.open("rb") as f:
                h.update(b"F" + hashlib.file_digest(f, "sha256").digest())
        else:
            h.update(b"D")
    return h.hexdigest()


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(_clean(obj), allow_nan=False))
    tmp.replace(path)


def _write_data(data: Path, x_train: np.ndarray, x_test: np.ndarray,
                tasks_by_seed: dict[int, list[TaskIndex]]) -> None:  # fmt: skip
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    np.save(data / "x_train.npy", x_train)
    np.save(data / "x_test.npy", x_test)
    for seed, tasks in tasks_by_seed.items():
        d = data / f"seed{seed}"
        d.mkdir()
        for t in tasks:
            np.save(d / f"task{t.task_id}_train_rows.npy", t.train_rows)
            np.save(d / f"task{t.task_id}_train_y.npy", t.y_train)
            np.save(d / f"task{t.task_id}_test_rows.npy", t.test_rows)
            np.save(d / f"task{t.task_id}_perm.npy", t.perm)


def _read_meta(out: Path) -> tuple[int, list[str]]:
    path = out / "meta.json"
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_META_BYTES:
            raise ValueError
        meta = json.loads(path.read_text())
        params = meta["params"]
        raw = meta.get("failures", [])
        if not isinstance(params, int) or isinstance(params, bool) or params < 0:
            raise ValueError
        if not isinstance(raw, list):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        return MAX_PARAMS + 1, ["the run produced no readable report"]
    failures = [
        "".join(c if c.isprintable() else " " for c in f)[:MAX_FAILURE_CHARS]
        for f in raw[:MAX_CHILD_FAILURES]
        if isinstance(f, str)
    ]
    return params, failures


def _preds_loader(out: Path, n_test: list[int], n_classes: int) -> Callable[[int, int], Any]:
    def load(i: int, j: int) -> np.ndarray | str:
        path = out / preds_name(i, j)
        cell = f"R[{i}][{j}]"
        try:
            st = os.lstat(path)
        except OSError:
            return f"no predictions for {cell}"
        if not stat.S_ISREG(st.st_mode) or st.st_size > n_test[j] * n_classes * 8 + 4096:
            return f"predictions for {cell} are not a plain file of the expected size"
        try:
            arr = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as e:
            return f"predictions for {cell} are unreadable: {type(e).__name__}"
        return arr if isinstance(arr, np.ndarray) else f"predictions for {cell} are not an array"

    return load


def _emit(on_line: Callable[[dict[str, Any]], None], event: dict[str, Any]) -> None:
    try:
        on_line(_clean(event))
    except Exception:  # noqa: BLE001 - a broken listener must not abort the run
        pass


def run_mode(
    exp_dir: Path,
    mode: str,
    mnist_path: Path,
    launch_child: ChildLauncher,
    on_line: Callable[[dict[str, Any]], None],
    timeout_s: float,
    per_run_s: float | None = None,
) -> ModeOutcome:
    """Runs every (condition, seed) of exp_dir/spec.json in mode; writes results_<mode>.json."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be smoke or full, got {mode!r}")
    start = time.monotonic()
    deadline = start + min(timeout_s, MAX_TOTAL_S)
    per_run = PER_RUN_S[mode] if per_run_s is None else per_run_s
    exp_dir = Path(exp_dir)
    spec_bytes = (exp_dir / "spec.json").read_bytes()
    learner_bytes = (exp_dir / "learner.py").read_bytes()
    spec = json.loads(spec_bytes)
    smoke = mode == "smoke"
    epochs = 1 if smoke else int(spec["epochs_per_task"])
    seeds = SMOKE_SEEDS if smoke else FULL_SEEDS
    benchmark, n_tasks = spec["benchmark"], int(spec["n_tasks"])

    x_tr, y_tr, x_te, y_te = load_mnist_raw(mnist_path)
    tasks_by_seed = {
        s: task_indices(benchmark, y_tr, y_te, x_tr.shape[1], n_tasks, s) for s in seeds
    }
    root = exp_dir / "runs" / mode
    data = root / "data"

    def elapsed() -> float:
        return time.monotonic() - start

    def stop(child: ChildRun, timed_out: bool) -> ModeOutcome:
        return ModeOutcome(child.returncode, timed_out, child.stderr_tail, elapsed(), None)

    try:
        shutil.rmtree(root, ignore_errors=True)
        _write_data(data, x_tr, x_te, tasks_by_seed)
        data_hash = tree_hash(data)
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            tasks = tasks_by_seed[seed]
            n_classes = tasks[0].n_classes
            for ci, cond in enumerate(spec["conditions"]):
                run_dir = root / f"seed{seed}" / f"c{ci}"
                inputs = run_dir / "inputs"
                for d in (inputs, run_dir / "outputs", run_dir / "work" / "tmp"):
                    d.mkdir(parents=True)
                (inputs / "learner.py").write_bytes(learner_bytes)
                condition = {**cond, "batch_size": int(spec["batch_size"]),
                             "epochs_per_task": epochs}  # fmt: skip
                run_cfg = {
                    "seed": seed, "condition": condition, "n_tasks": n_tasks,
                    "epochs_per_task": epochs, "n_classes": n_classes,
                    "max_params": MAX_PARAMS, "data_dir": str(data.resolve()),
                }  # fmt: skip
                (inputs / "run.json").write_text(json.dumps(run_cfg))
                inputs_hash = tree_hash(inputs)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return stop(ChildRun(-9, True, "experiment time limit reached", 0.0), True)
                child = launch_child(run_dir, data, min(per_run, remaining))
                if child.timed_out:
                    return stop(child, True)
                if child.returncode != 0:
                    return stop(child, False)

                failures: list[str] = []
                if tree_hash(data) != data_hash or tree_hash(inputs) != inputs_hash:
                    failures.append(TAMPERED)
                    _write_data(data, x_tr, x_te, tasks_by_seed)
                    data_hash = tree_hash(data)
                for name, want in (("spec.json", spec_bytes), ("learner.py", learner_bytes)):
                    path = exp_dir / name
                    if not path.is_file() or path.is_symlink() or path.read_bytes() != want:
                        failures.append(f"{name} was modified during the run")
                        path.unlink(missing_ok=True)
                        path.write_bytes(want)
                params, child_failures = _read_meta(run_dir / "outputs")
                result = evaluate(
                    _preds_loader(run_dir / "outputs", [len(t.y_test) for t in tasks], n_classes),
                    [t.y_test for t in tasks], n_classes, params=params, seconds=child.seconds,
                    failures=failures + child_failures,
                )  # fmt: skip
                result.check_failures = list(
                    dict.fromkeys(
                        result.check_failures
                        + run_checks(result, cond, benchmark, smoke, max_run_s=per_run)
                    )
                )
                runs.append({"condition": cond["name"], "seed": seed, **asdict(result)})
                shutil.rmtree(run_dir, ignore_errors=True)
                _emit(on_line, {
                    "event": "run", "condition": cond["name"], "seed": seed,
                    "seconds": result.seconds, "acc": result.acc,
                    "check_failures": result.check_failures,
                })  # fmt: skip
        results = {"mode": mode, "runs": runs}
        _write_json(exp_dir / f"results_{mode}.json", results)
        return ModeOutcome(0, False, "", elapsed(), _clean(results))
    finally:
        shutil.rmtree(root, ignore_errors=True)
