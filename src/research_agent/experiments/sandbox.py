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
from typing import Literal, Protocol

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


class SandboxExecLauncher:
    def __init__(self, python: Path, harness_root: Path, mnist: Path | None = None) -> None:
        if not Path(SANDBOX_EXEC).exists():
            raise SandboxUnavailable(f"{SANDBOX_EXEC} not found; experiments need macOS")
        self.python = python
        self.harness_root = harness_root
        self.mnist = mnist

    def _prefixes(self) -> tuple[str, str]:
        # venv prefix, plus the interpreter install it links to
        out = subprocess.run(
            [str(self.python), "-I", "-c", "import sys;print(sys.prefix);print(sys.base_prefix)"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        return _real(Path(out[0])), _real(Path(out[1]))

    def _argv(self, exp_dir: Path, mode: Mode) -> list[str]:
        prefix, base = self._prefixes()
        mnist = self.mnist or Path("/nonexistent-mnist")
        return [
            SANDBOX_EXEC,
            "-f", str(PROFILE),
            "-D", f"EXP_DIR={_real(exp_dir)}",
            "-D", f"PY_PREFIX={prefix}",
            "-D", f"PY_BASE_PREFIX={base}",
            "-D", f"HARNESS_ROOT={_real(self.harness_root)}",
            "-D", f"MNIST_PATH={_real(mnist)}",
            str(self.python), "-m", "experiments_harness.entry", str(exp_dir), "--mode", mode,
        ]  # fmt: skip

    def _env(self, exp_dir: Path) -> dict[str, str]:
        tmp = exp_dir / ".tmp"
        tmp.mkdir(exist_ok=True)
        env = {
            "PATH": SAFE_PATH,
            "HOME": str(exp_dir),
            "TMPDIR": str(tmp),
            "XDG_CACHE_HOME": str(tmp),
            "MPLCONFIGDIR": str(tmp),
            "JAX_PLATFORMS": "cpu",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": _real(self.harness_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        if self.mnist is not None:
            env["RA_MNIST_PATH"] = _real(self.mnist)
        return env

    def run(
        self,
        exp_dir: Path,
        mode: Mode,
        timeout_s: float,
        on_line: Callable[[dict], None],
    ) -> LaunchResult:
        exp_dir = exp_dir.resolve()
        argv = self._argv(exp_dir, mode)
        env = self._env(exp_dir)
        start = time.monotonic()
        stderr_tail: deque[str] = deque()
        stderr_size = 0
        lock = threading.Lock()

        with (exp_dir / "sandbox.log").open("w") as log:
            proc = subprocess.Popen(
                argv,
                cwd=exp_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )

            def pump_err() -> None:
                nonlocal stderr_size
                assert proc.stderr is not None
                for line in proc.stderr:
                    with lock:
                        log.write(f"[stderr] {line}")
                        stderr_tail.append(line)
                        stderr_size += len(line)
                        while stderr_size > STDERR_TAIL_CHARS and len(stderr_tail) > 1:
                            stderr_size -= len(stderr_tail.popleft())

            def pump_out() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    with lock:
                        log.write(line)
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        on_line(obj)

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
        return LaunchResult(proc.returncode, timed_out, tail, time.monotonic() - start)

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
