import json
import os
import signal
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

from experiments_harness.parent import ChildHandle, run_mode

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
PROFILE = Path(__file__).with_name("sandbox.sb")
SAFE_PATH = "/usr/bin:/bin"
LOG_MAX_BYTES = 1_000_000
LOG_TRUNCATED = "[log truncated at 1 MB]"
CHILD_FSIZE_BYTES = 64 * 1024 * 1024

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
# The file-size limit is set (soft and hard) before any learner code exists in the process;
# ignoring SIGXFSZ turns an oversized write into an OSError instead of a kill.
CHILD_BOOT = (
    "import resource, runpy, signal, sys; "
    f"resource.setrlimit(resource.RLIMIT_FSIZE, ({CHILD_FSIZE_BYTES}, {CHILD_FSIZE_BYTES})); "
    "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
    "sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[1:]; "
    "runpy.run_module('experiments_harness.child', run_name='__main__', alter_sys=True)"
)


class _CappedLog:
    """Text log that stops at LOG_MAX_BYTES with one marker line; the child controls its input."""

    def __init__(self, path: Path, mode: str) -> None:
        self._f = path.open(mode, encoding="utf-8", errors="replace")
        self._size = self._f.tell() if mode == "a" else 0
        self._full = self._size >= LOG_MAX_BYTES
        self._lock = threading.Lock()

    def write(self, text: str) -> None:
        with self._lock:
            if self._full:
                return
            room = LOG_MAX_BYTES - self._size
            data = text.encode("utf-8", errors="replace")
            if len(data) > room:
                data = data[:room] + f"\n{LOG_TRUNCATED}\n".encode()
                self._full = True
            self._f.write(data.decode("utf-8", errors="replace"))
            self._f.flush()
            self._size += len(data)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._f.close()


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
        # Absolute without resolving symlinks: children start in their own work dir, and the
        # venv interpreter must keep its venv path.
        self.python = python.absolute()
        self.harness_root = harness_root.absolute()
        self.mnist = mnist.absolute() if mnist is not None else None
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

    def _params(self, run_dir: Path) -> dict[str, str]:
        prefix, base = self._prefixes()
        return {
            "PYTHON": os.path.abspath(self.python),
            "PYTHON_REAL": _real(self.python),
            # framework builds (Homebrew, python.org) re-exec this stub at startup
            "PYTHON_APP": os.path.join(base, "Resources/Python.app/Contents/MacOS/Python"),
            "PY_PREFIX": prefix,
            "PY_BASE_PREFIX": base,
            "HARNESS_ROOT": _real(self.harness_root),
            "RUN_DIR": _real(run_dir),
            "WORK_DIR": _real(run_dir / "work"),
        }

    def _profile(self, params: dict[str, str]) -> str:
        # stat() is allowed only on the read allowlist and the directories above it
        roots = [params[k] for k in ("PY_PREFIX", "PY_BASE_PREFIX", "HARNESS_ROOT", "RUN_DIR",
                                     "PYTHON", "PYTHON_REAL")]  # fmt: skip
        links = sorted(
            set().union(*(_symlinks(p) for p in (params["PYTHON"], params["PY_PREFIX"])))
        )
        meta = " ".join(f"(literal {_sb(a)})" for a in _ancestors(roots + links))
        extra = f"\n(allow file-read-metadata {meta})\n" if meta else ""
        if links:
            extra += "(allow file-read* " + " ".join(f"(literal {_sb(a)})" for a in links) + ")\n"
        return PROFILE.read_text() + extra

    def _argv(self, run_dir: Path) -> list[str]:
        params = self._params(run_dir)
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

    def start_child(
        self, run_dir: Path, timeout_s: float, log: Callable[[str], None] | None = None
    ) -> ChildHandle:
        """One sandboxed child on protocol pipes; its stderr goes to log only, never to listeners."""
        run_dir = run_dir.resolve()
        (run_dir / "work").mkdir(parents=True, exist_ok=True)
        return ChildHandle(
            self._argv(run_dir), cwd=run_dir / "work", env=self._env(run_dir),
            timeout_s=timeout_s, log=log,
        )  # fmt: skip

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
        # the smoke log is kept when the full run starts; a new smoke run starts afresh
        with _CappedLog(exp_dir / "sandbox.log", "w" if mode == "smoke" else "a") as log:

            def child(run_dir: Path, budget_s: float) -> ChildHandle:
                log.write(f"=== {mode} {run_dir.relative_to(exp_dir)}\n")
                return self.start_child(run_dir, budget_s, log.write)

            out = run_mode(
                exp_dir, mode, self.mnist, child, on_line, timeout_s,
                per_run_s=self.per_run_s.get(mode),
            )  # fmt: skip
        return LaunchResult(out.returncode, out.timed_out, out.stderr_tail, out.seconds)
