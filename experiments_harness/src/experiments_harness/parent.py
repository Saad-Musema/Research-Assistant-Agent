"""Trusted orchestration of a smoke or full run; runs in the app process, never in the sandbox.

For each (condition, seed) it launches one untrusted child and drives it over a pipe: task i's
training data is released only when the child asks for task i, after every prediction for task
i-1 is already in parent memory. The child never sees test labels or any file of the run's data,
and nothing it writes or prints is read back except bounded protocol messages."""

import codecs
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

from . import protocol
from .checks import MAX_RUN_S, run_checks
from .data import TaskIndex, load_mnist_raw, task_indices
from .harness import MAX_PARAMS, evaluate

FULL_SEEDS = (0, 1, 2)
SMOKE_SEEDS = (0,)
PER_RUN_S = {"smoke": 60.0, "full": MAX_RUN_S}
MAX_TOTAL_S = 900.0
MAX_MSG_BYTES = 50 * 1024 * 1024
MAX_CHILD_FAILURES = 20
MAX_FAILURE_CHARS = 300
STDERR_TAIL_CHARS = 4000
TERM_GRACE_S = 0.5
JOIN_GRACE_S = 2.0
TAMPERED = "run inputs were modified during the run"
NO_REPORT = "the run produced no readable report"


@dataclass(frozen=True)
class ChildRun:
    returncode: int
    timed_out: bool
    stderr_tail: str
    seconds: float


def kill_group(proc: "subprocess.Popen[bytes]") -> None:
    """SIGTERM then SIGKILL to the child's process group (it leads its own session)."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.wait()
        return
    deadline = time.monotonic() + TERM_GRACE_S
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.02)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # macOS returns EPERM for a group holding only zombies
    proc.wait()


class ChildHandle:
    """A started child: protocol pipes, a deadline watchdog, and a stderr pump.

    stderr text goes to `log` (which bounds it) and into a short tail; it is never parsed."""

    def __init__(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.start = time.monotonic()
        self.proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
        )  # fmt: skip
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self.stdin: IO[bytes] = self.proc.stdin
        self.stdout: IO[bytes] = self.proc.stdout
        self.timed_out = False
        self._tail = ""
        self._lock = threading.Lock()
        self._log = log
        self._timer = threading.Timer(max(timeout_s, 0.0), self._expire)
        self._timer.daemon = True
        self._timer.start()
        self._pump = threading.Thread(target=self._pump_err, daemon=True)
        self._pump.start()

    def _expire(self) -> None:
        self.timed_out = True
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def _pump_err(self) -> None:
        err = self.proc.stderr
        assert err is not None
        decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
        while chunk := err.read1(65536):  # type: ignore[attr-defined]
            text = decode(chunk)
            if self._log is not None:
                self._log(text)
            with self._lock:
                self._tail = (self._tail + text)[-STDERR_TAIL_CHARS:]

    def finish(self, kill: bool = False) -> ChildRun:
        """Closes stdin, waits for exit (the watchdog bounds the wait) or kills now, reaps."""
        try:
            self.stdin.close()
        except OSError:
            pass
        if kill:
            kill_group(self.proc)
        self.proc.wait()
        self._timer.cancel()
        kill_group(self.proc)  # also reaps stragglers left behind by a clean exit
        self._pump.join(timeout=JOIN_GRACE_S)
        self.stdout.close()
        with self._lock:
            tail = self._tail
        return ChildRun(self.proc.returncode, self.timed_out, tail, time.monotonic() - self.start)


# (run_dir, timeout_s) -> a started child; the launcher owns isolation.
ChildLauncher = Callable[[Path, float], ChildHandle]


@dataclass(frozen=True)
class ModeOutcome:
    returncode: int
    timed_out: bool
    stderr_tail: str
    seconds: float
    results: dict[str, Any] | None


@dataclass
class Session:
    preds: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    report: dict[str, Any] | None = None
    violation: str | None = None

    def lookup(self, i: int, j: int) -> np.ndarray | str:
        return self.preds.get((i, j), f"no predictions for R[{i}][{j}]")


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


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def drive(
    child: ChildHandle,
    init: dict[str, Any],
    tasks: list[TaskIndex],
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> Session:
    """Answers the child's requests in protocol order. Predictions for (i, j) are accepted once,
    and only while task i is the latest released, so earlier rows of R cannot be rewritten."""
    s = Session()
    current = -1
    try:
        protocol.send(child.stdin, {"kind": "init", **init})
        while True:
            header, arrays = protocol.recv(child.stdout, MAX_MSG_BYTES)
            kind = header.get("kind")
            task, after = _int(header.get("task")), _int(header.get("after"))
            if kind == "next" and task == current + 1 and task < len(tasks):
                current = task
                t = tasks[task]
                protocol.send(child.stdin, {"kind": "train", "task": task},
                              (x_train[t.train_rows][:, t.perm], t.y_train))  # fmt: skip
            elif kind == "test" and task is not None and 0 <= task <= current:
                t = tasks[task]
                protocol.send(child.stdin, {"kind": "test", "task": task},
                              (x_test[t.test_rows][:, t.perm],))  # fmt: skip
            elif (
                kind == "preds" and after == current and task is not None and 0 <= task <= after
                and (after, task) not in s.preds and len(arrays) == 1
            ):  # fmt: skip
                s.preds[(after, task)] = arrays[0]
            elif kind == "report":
                s.report = header
                return s
            else:
                s.violation = f"unexpected message {str(kind)[:40]!r} after task {current}"
                return s
    except protocol.ProtocolError as e:
        s.violation = str(e)[:MAX_FAILURE_CHARS]
    except (EOFError, OSError):
        pass  # the child exited, crashed or was killed; finish() says which
    return s


def _report(report: dict[str, Any] | None) -> tuple[int, list[str]]:
    params = _int(report.get("params")) if report else None
    raw = report.get("failures") if report else None
    if params is None or params < 0 or not isinstance(raw, list):
        return MAX_PARAMS + 1, [NO_REPORT]
    failures = [
        "".join(c if c.isprintable() else " " for c in f)[:MAX_FAILURE_CHARS]
        for f in raw[:MAX_CHILD_FAILURES]
        if isinstance(f, str)
    ]
    return params, failures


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
    root = exp_dir / "runs" / mode

    def elapsed() -> float:
        return time.monotonic() - start

    def stop(child: ChildRun, timed_out: bool) -> ModeOutcome:
        return ModeOutcome(child.returncode, timed_out, child.stderr_tail, elapsed(), None)

    try:
        shutil.rmtree(root, ignore_errors=True)
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            tasks = task_indices(benchmark, y_tr, y_te, x_tr.shape[1], n_tasks, seed)
            n_classes = tasks[0].n_classes
            for ci, cond in enumerate(spec["conditions"]):
                run_dir = root / f"seed{seed}" / f"c{ci}"
                inputs = run_dir / "inputs"
                for d in (inputs, run_dir / "work" / "tmp"):
                    d.mkdir(parents=True)
                (inputs / "learner.py").write_bytes(learner_bytes)
                inputs_hash = tree_hash(inputs)
                condition = {**cond, "batch_size": int(spec["batch_size"]),
                             "epochs_per_task": epochs}  # fmt: skip
                init = {
                    "seed": seed, "condition": condition, "n_tasks": n_tasks,
                    "epochs_per_task": epochs, "n_classes": n_classes,
                    "input_dim": int(x_tr.shape[1]), "max_params": MAX_PARAMS,
                }  # fmt: skip
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return stop(ChildRun(-9, True, "experiment time limit reached", 0.0), True)
                handle = launch_child(run_dir, min(per_run, remaining))
                session = drive(handle, init, tasks, x_tr, x_te)
                child = handle.finish(kill=session.violation is not None)
                if child.timed_out:
                    return stop(child, True)
                if session.violation is None and child.returncode != 0:
                    return stop(child, False)

                failures: list[str] = []
                if session.violation is not None:
                    failures.append(f"the run broke the harness protocol: {session.violation}")
                if tree_hash(inputs) != inputs_hash:
                    failures.append(TAMPERED)
                for name, want in (("spec.json", spec_bytes), ("learner.py", learner_bytes)):
                    path = exp_dir / name
                    if not path.is_file() or path.is_symlink() or path.read_bytes() != want:
                        failures.append(f"{name} was modified during the run")
                        path.unlink(missing_ok=True)
                        path.write_bytes(want)
                params, child_failures = _report(session.report)
                result = evaluate(
                    session.lookup, [t.y_test for t in tasks], n_classes, params=params,
                    seconds=child.seconds, failures=failures + child_failures,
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
