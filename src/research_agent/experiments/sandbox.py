import json
import os
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, TextIO

from experiments_harness.parent import ChildRun, run_mode

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
PROFILE = Path(__file__).with_name("sandbox.sb")
SAFE_PATH = "/usr/bin:/bin"
STDERR_TAIL_CHARS = 4000
JOIN_GRACE_S = 2.0
TERM_GRACE_S = 0.5

Mode = Literal["smoke", "full"]


class SandboxUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class LaunchResult:
    returncode: int
    timed_out: bool
    stderr_tail: str
    seconds: float


class Launcher(Protocol):
    def run(
        self,
        exp_dir: Path,
        mode: Mode,
        timeout_s: float,
        on_line: Callable[[dict], None],
    ) -> LaunchResult: ...


class FakeLauncher:
    """Test double: replays progress lines and writes canned results files."""

    def __init__(
        self,
        results_by_mode: dict[str, dict],
        lines: list[dict] | None = None,
        timed_out: bool = False,
    ) -> None:
        self.results_by_mode = results_by_mode
        self.lines = lines or []
        self.timed_out = timed_out
        self.calls: list[tuple[Path, str, float]] = []

    def run(
        self,
        exp_dir: Path,
        mode: Mode,
        timeout_s: float,
        on_line: Callable[[dict], None],
    ) -> LaunchResult:
        self.calls.append((exp_dir, mode, timeout_s))
        for line in self.lines:
            on_line(line)
        if self.timed_out:
            return LaunchResult(-signal.SIGKILL, True, "", timeout_s)
        if mode in self.results_by_mode:
            (exp_dir / f"results_{mode}.json").write_text(json.dumps(self.results_by_mode[mode]))
        return LaunchResult(0, False, "", 0.0)


def _real(p: Path) -> str:
    return os.path.realpath(p)


def _ancestors(paths: list[str]) -> list[str]:
    out: set[str] = set()
    for p in paths:
        parent = os.path.dirname(p)
        while parent not in out and parent != "/":
            out.add(parent)
            parent = os.path.dirname(parent)
    return sorted(out)


def _symlinks(path: str, depth: int = 0) -> set[str]:
    """Every symlink met while resolving path, so the kernel can follow the chain."""
    out: set[str] = set()
    if depth > 16:
        return out
    cur = "/"
    for part in Path(path).parts[1:]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            out.add(cur)
            target = os.path.join(os.path.dirname(cur), os.readlink(cur))
            out |= _symlinks(os.path.normpath(target), depth + 1)
            cur = os.path.realpath(cur)
    return out


def _sb(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# Runs experiments_harness.child from HARNESS_ROOT under -I, which ignores PYTHONPATH and the cwd.
CHILD_BOOT = (
    "import runpy, sys; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[1:]; "
    "runpy.run_module('experiments_harness.child', run_name='__main__', alter_sys=True)"
)


class SandboxExecLauncher:
    """Trusted parent: orchestrates one sandboxed child per (condition, seed) and scores it."""

    def __init__(
        self,
        python: Path,
        harness_root: Path,
        mnist: Path | None = None,
        per_run_s: dict[str, float] | None = None,
    ) -> None:
        if not Path(SANDBOX_EXEC).exists():
            raise SandboxUnavailable(f"{SANDBOX_EXEC} not found; experiments need macOS")
        self.python = python
        self.harness_root = harness_root
        self.mnist = mnist
        self.per_run_s = per_run_s or {}
        self._prefix_cache: tuple[str, str] | None = None

    def _prefixes(self) -> tuple[str, str]:
        # venv prefix, plus the interpreter install it links to
        if self._prefix_cache is None:
            out = subprocess.run(
                [str(self.python), "-I", "-c",
                 "import sys;print(sys.prefix);print(sys.base_prefix)"],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()  # fmt: skip
            self._prefix_cache = _real(Path(out[0])), _real(Path(out[1]))
        return self._prefix_cache

    def _params(self, run_dir: Path, data_dir: Path) -> dict[str, str]:
        prefix, base = self._prefixes()
        return {
            "PYTHON": os.path.abspath(self.python),
            "PYTHON_REAL": _real(self.python),
            # framework builds (Homebrew, python.org) re-exec this stub at startup
            "PYTHON_APP": os.path.join(base, "Resources/Python.app/Contents/MacOS/Python"),
            "PY_PREFIX": prefix,
            "PY_BASE_PREFIX": base,
            "HARNESS_ROOT": _real(self.harness_root),
            "DATA_DIR": _real(data_dir),
            "RUN_DIR": _real(run_dir),
            "OUT_DIR": _real(run_dir / "outputs"),
            "WORK_DIR": _real(run_dir / "work"),
        }

    def _profile(self, params: dict[str, str]) -> str:
        # stat() is allowed only on the read allowlist and the directories above it
        roots = [params[k] for k in ("PY_PREFIX", "PY_BASE_PREFIX", "HARNESS_ROOT", "DATA_DIR",
                                     "RUN_DIR", "PYTHON", "PYTHON_REAL")]  # fmt: skip
        links = sorted(set().union(*(_symlinks(p) for p in (params["PYTHON"], params["PY_PREFIX"]))))
        meta = " ".join(f"(literal {_sb(a)})" for a in _ancestors(roots + links))
        extra = f"\n(allow file-read-metadata {meta})\n" if meta else ""
        if links:
            extra += "(allow file-read* " + " ".join(f"(literal {_sb(a)})" for a in links) + ")\n"
        return PROFILE.read_text() + extra

    def _argv(self, run_dir: Path, data_dir: Path) -> list[str]:
        params = self._params(run_dir, data_dir)
        argv = [SANDBOX_EXEC, "-p", self._profile(params)]
        for k, v in params.items():
            argv += ["-D", f"{k}={v}"]
        return [*argv, str(self.python), "-I", "-B", "-u", "-c", CHILD_BOOT,
                params["HARNESS_ROOT"], params["RUN_DIR"]]  # fmt: skip

    def _env(self, run_dir: Path) -> dict[str, str]:
        work = run_dir / "work"
        tmp = work / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        return {
            "PATH": SAFE_PATH,
            "HOME": str(work),
            "TMPDIR": str(tmp),
            "XDG_CACHE_HOME": str(tmp),
            "MPLCONFIGDIR": str(tmp),
            "JAX_PLATFORMS": "cpu",
            "OMP_NUM_THREADS": "1",
        }

    def launch_child(
        self, run_dir: Path, data_dir: Path, timeout_s: float, log: TextIO | None = None
    ) -> ChildRun:
        """One sandboxed child; stdout and stderr go to log only, never to listeners."""
        run_dir = run_dir.resolve()
        for d in ("outputs", "work"):
            (run_dir / d).mkdir(parents=True, exist_ok=True)
        argv = self._argv(run_dir, data_dir)
        env = self._env(run_dir)
        start = time.monotonic()
        stderr_tail: deque[str] = deque()
        stderr_size = 0
        lock = threading.Lock()
        proc = subprocess.Popen(
            argv,
            cwd=run_dir / "work",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )

        def write(line: str) -> None:
            if log is not None:
                with lock:
                    log.write(line)

        def pump_err() -> None:
            nonlocal stderr_size
            assert proc.stderr is not None
            for line in proc.stderr:
                write(f"[stderr] {line}")
                with lock:
                    stderr_tail.append(line)
                    stderr_size += len(line)
                    while stderr_size > STDERR_TAIL_CHARS and len(stderr_tail) > 1:
                        stderr_size -= len(stderr_tail.popleft())

        def pump_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                write(line)

        threads = [threading.Thread(target=f, daemon=True) for f in (pump_err, pump_out)]
        for t in threads:
            t.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # also reaps stragglers left behind by a clean exit
            self._kill_group(proc)
        for t in threads:
            t.join(timeout=JOIN_GRACE_S)
        with lock:
            tail = "".join(stderr_tail)[-STDERR_TAIL_CHARS:]
        return ChildRun(proc.returncode, timed_out, tail, time.monotonic() - start)

    def run(
        self,
        exp_dir: Path,
        mode: Mode,
        timeout_s: float,
        on_line: Callable[[dict], None],
    ) -> LaunchResult:
        if self.mnist is None:
            raise ValueError("SandboxExecLauncher.run needs the MNIST path")
        exp_dir = exp_dir.resolve()
        with (exp_dir / "sandbox.log").open("w") as log:

            def child(run_dir: Path, data_dir: Path, budget_s: float) -> ChildRun:
                log.write(f"=== {run_dir.relative_to(exp_dir)}\n")
                log.flush()
                return self.launch_child(run_dir, data_dir, budget_s, log)

            out = run_mode(
                exp_dir, mode, self.mnist, child, on_line, timeout_s,
                per_run_s=self.per_run_s.get(mode),
            )  # fmt: skip
        return LaunchResult(out.returncode, out.timed_out, out.stderr_tail, out.seconds)

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        pgid = proc.pid  # start_new_session makes the child its own group leader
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
