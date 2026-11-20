import json
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from research_agent.experiments.sandbox import (
    FakeLauncher,
    SandboxExecLauncher,
    SandboxUnavailable,
)

darwin_only = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS-only")
MAIN_CHECKOUT = Path("/Users/mac/Desktop/Research-Assistant-Agent")


def test_fake_launcher_streams_lines(tmp_path: Path) -> None:
    fake = FakeLauncher({"smoke": {"ok": True}}, lines=[{"event": "a"}, {"event": "b"}])
    got: list[dict] = []
    res = fake.run(tmp_path, "smoke", 5.0, got.append)
    assert got == [{"event": "a"}, {"event": "b"}]
    assert res.returncode == 0 and not res.timed_out
    assert json.loads((tmp_path / "results_smoke.json").read_text()) == {"ok": True}


def test_fake_launcher_timeout(tmp_path: Path) -> None:
    res = FakeLauncher({}, timed_out=True).run(tmp_path, "full", 1.0, lambda _: None)
    assert res.timed_out


def test_unavailable_without_sandbox_exec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("research_agent.experiments.sandbox.SANDBOX_EXEC", str(tmp_path / "nope"))
    with pytest.raises(SandboxUnavailable):
        SandboxExecLauncher(Path(sys.executable), tmp_path)


def make_harness(root: Path, body: str) -> Path:
    pkg = root / "experiments_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "entry.py").write_text(textwrap.dedent(body))
    return root


def launch(
    tmp_path: Path, body: str, timeout_s: float = 20.0, python: Path | None = None
) -> tuple[object, list[dict], Path]:
    harness = make_harness(tmp_path / "harness", body)
    exp = tmp_path / "exp"
    exp.mkdir()
    launcher = SandboxExecLauncher(python or Path(sys.executable), harness)
    got: list[dict] = []
    return launcher.run(exp, "smoke", timeout_s, got.append), got, exp


@darwin_only
def test_runs_and_streams_json_lines(tmp_path: Path) -> None:
    body = """
        import json, os, sys
        print("not json noise")
        print(json.dumps({"event": "hello", "home": os.environ["HOME"]}))
        open(sys.argv[1] + "/results_smoke.json", "w").write("{}")
    """
    res, got, exp = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail  # type: ignore[attr-defined]
    assert got and got[0]["event"] == "hello" and got[0]["home"] == str(exp.resolve())
    assert (exp / "results_smoke.json").exists()
    assert "not json noise" in (exp / "sandbox.log").read_text()


@darwin_only
def test_network_is_denied(tmp_path: Path) -> None:
    # a live local listener, so an unsandboxed connect would succeed
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    body = f"""
        import json, socket
        out = {{}}
        for name, fn in {{
            "tcp": lambda: socket.create_connection(("127.0.0.1", {port}), timeout=2),
            "udp": lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", {port})),
            "dns": lambda: socket.getaddrinfo("example.com", 80),
        }}.items():
            try:
                fn()
                out[name] = "allowed"
            except OSError:
                out[name] = "denied"
        print(json.dumps(out))
    """
    try:
        res, got, _ = launch(tmp_path, body)
    finally:
        listener.close()
    assert res.returncode == 0, res.stderr_tail  # type: ignore[attr-defined]
    assert got == [{"tcp": "denied", "udp": "denied", "dns": "denied"}]


@darwin_only
def test_write_outside_exp_dir_denied(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    body = f"""
        import json, os, sys
        out = {{}}
        for name, path in {{"outside": {str(outside)!r}, "home_dotfile": os.path.expanduser("~/../x"),
                           "inside": sys.argv[1] + "/ok.txt"}}.items():
            try:
                open(path, "w").write("x")
                out[name] = "written"
            except OSError:
                out[name] = "denied"
        print(json.dumps(out))
    """
    res, got, exp = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail  # type: ignore[attr-defined]
    assert got == [{"outside": "denied", "home_dotfile": "denied", "inside": "written"}]
    assert not outside.exists() and (exp / "ok.txt").exists()


@darwin_only
def test_secrets_outside_allowlist_unreadable(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("hunter2")
    body = f"""
        import json
        try:
            open({str(secret)!r}).read()
            r = "read"
        except OSError:
            r = "denied"
        print(json.dumps({{"r": r}}))
    """
    res, got, _ = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail  # type: ignore[attr-defined]
    assert got == [{"r": "denied"}]


@darwin_only
def test_crash_reports_stderr_tail(tmp_path: Path) -> None:
    res, _, _ = launch(tmp_path, "raise RuntimeError('boom')\n")
    assert res.returncode != 0 and not res.timed_out  # type: ignore[attr-defined]
    assert "boom" in res.stderr_tail  # type: ignore[attr-defined]


def _pid_alive(pid: int) -> bool:
    # kill(pid, 0) gives EPERM on a dying process; ps state is unambiguous
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], check=False, capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


@darwin_only
def test_timeout_kills_process_group(tmp_path: Path) -> None:
    pidfile = tmp_path / "exp" / "child.pid"
    body = f"""
        import subprocess, sys, time, json
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open({str(pidfile)!r}, "w").write(str(child.pid))
        print(json.dumps({{"event": "spawned"}}), flush=True)
        time.sleep(60)
    """
    t0 = time.monotonic()
    res, got, _ = launch(tmp_path, body, timeout_s=3.0)
    assert res.timed_out  # type: ignore[attr-defined]
    assert time.monotonic() - t0 < 15
    assert got == [{"event": "spawned"}]
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 3
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)


@darwin_only
def test_clean_exit_reaps_orphan_children(tmp_path: Path) -> None:
    pidfile = tmp_path / "exp" / "child.pid"
    body = f"""
        import subprocess, sys
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open({str(pidfile)!r}, "w").write(str(child.pid))
    """
    res, _, _ = launch(tmp_path, body)
    assert res.returncode == 0 and not res.timed_out  # type: ignore[attr-defined]
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 3
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)


EXP_PY = MAIN_CHECKOUT / "experiments" / ".venv" / "bin" / "python"


@pytest.mark.slow
@darwin_only
@pytest.mark.skipif(not EXP_PY.exists(), reason="experiment env not installed")
def test_experiment_env_imports_numpy_torch_jax(tmp_path: Path) -> None:
    mnist = MAIN_CHECKOUT / "data" / "mnist.npz"
    body = """
        import json, os, sys
        import numpy as np, torch, jax, jax.numpy as jnp
        x = jnp.ones((4, 4)) @ jnp.ones((4, 4))
        t = torch.ones(2, 2) @ torch.ones(2, 2)
        m = np.load(os.environ["RA_MNIST_PATH"])
        print(json.dumps({"jax": float(x.sum()), "torch": float(t.sum()),
                          "mnist": list(m["x_train"].shape), "backend": jax.default_backend()}))
    """
    harness = make_harness(tmp_path / "harness", body)
    exp = tmp_path / "exp"
    exp.mkdir()
    got: list[dict] = []
    res = SandboxExecLauncher(EXP_PY, harness, mnist=mnist).run(exp, "smoke", 120.0, got.append)
    assert res.returncode == 0, res.stderr_tail
    assert got == [{"jax": 64.0, "torch": 8.0, "mnist": [60000, 28, 28], "backend": "cpu"}]
