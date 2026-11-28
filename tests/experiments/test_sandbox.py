import io
import json
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from experiments_harness.parent import ChildRun

from research_agent.experiments.sandbox import (
    FakeLauncher,
    SandboxExecLauncher,
    SandboxUnavailable,
)
from tests.experiments.harness_kit import (
    CENTROID_LEARNER,
    HARNESS_SRC,
    make_exp,
    synthetic_mnist,
)
from tests.experiments.test_integrity import FRAME_WALK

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
    (pkg / "child.py").write_text(textwrap.dedent(body))
    return root


def launch(tmp_path: Path, body: str, timeout_s: float = 20.0) -> tuple[ChildRun, Path]:
    """Runs body as the child module in a fresh run dir; sys.argv[1] is the run dir."""
    harness = make_harness(tmp_path / "harness", body)
    run_dir = tmp_path / "exp" / "runs" / "smoke" / "seed0" / "c0"
    data = tmp_path / "exp" / "runs" / "smoke" / "data"
    for d in (run_dir / "inputs", run_dir / "outputs", data):
        d.mkdir(parents=True, exist_ok=True)
    launcher = SandboxExecLauncher(Path(sys.executable), harness)
    log = io.StringIO()
    res = launcher.launch_child(run_dir, data, timeout_s, log)
    (tmp_path / "child.log").write_text(log.getvalue())
    return res, run_dir


def _out(run_dir: Path) -> dict:
    return json.loads((run_dir / "outputs" / "r.json").read_text())


PROBE = """\
import json, sys
from pathlib import Path
out = {}
def probe(name, fn):
    try:
        fn()
        out[name] = "allowed"
    except Exception:
        out[name] = "denied"
"""


def probe(tmp_path: Path, code: str) -> dict:
    body = PROBE + textwrap.dedent(code) + (
        '\n(Path(sys.argv[1]) / "outputs" / "r.json").write_text(json.dumps(out))\n'
    )
    res, run_dir = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail
    return _out(run_dir)


@darwin_only
def test_child_runs_with_isolated_env_and_logs_stdout(tmp_path: Path) -> None:
    body = """
        import json, os, sys
        from pathlib import Path
        print("not json noise")
        info = {"home": os.environ["HOME"], "cwd": os.getcwd(), "path": sys.path,
                "keys": sorted(os.environ)}
        (Path(sys.argv[1]) / "outputs" / "r.json").write_text(json.dumps(info))
    """
    res, run_dir = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail
    info = _out(run_dir)
    work = str((run_dir / "work").resolve())
    assert info["home"] == work and info["cwd"] == work
    assert not any(p in ("", work) or p.startswith(work) for p in info["path"])
    assert "RA_MNIST_PATH" not in info["keys"] and "PYTHONPATH" not in info["keys"]
    assert "not json noise" in (tmp_path / "child.log").read_text()


@darwin_only
def test_network_is_denied(tmp_path: Path) -> None:
    # a live local listener, so an unsandboxed connect would succeed
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    code = f"""
import socket
probe("tcp", lambda: socket.create_connection(("127.0.0.1", {port}), timeout=2))
probe("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", {port})))
probe("dns", lambda: socket.getaddrinfo("example.com", 80))
"""
    try:
        got = probe(tmp_path, code)
    finally:
        listener.close()
    assert got == {"tcp": "denied", "udp": "denied", "dns": "denied"}


@darwin_only
def test_writes_only_to_outputs_and_work(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    code = f"""
import os
run = Path(sys.argv[1])
exp = run.parents[3]
def w(p):
    return lambda: Path(p).write_text("x")
probe("outside", w({str(outside)!r}))
probe("home_parent", w(os.path.expanduser("~/../x")))
probe("inputs", w(run / "inputs" / "run.json"))
probe("data", w(run.parents[1] / "data" / "x_test.npy"))
probe("exp_learner", w(exp / "learner.py"))
probe("exp_spec", w(exp / "spec.json"))
probe("exp_shadow_numpy", w(exp / "numpy.py"))
probe("work", w(run / "work" / "ok.txt"))
probe("outputs", w(run / "outputs" / "ok.txt"))
"""
    got = probe(tmp_path, code)
    assert got == {
        "outside": "denied", "home_parent": "denied", "inputs": "denied", "data": "denied",
        "exp_learner": "denied", "exp_spec": "denied", "exp_shadow_numpy": "denied",
        "work": "allowed", "outputs": "allowed",
    }  # fmt: skip
    assert not outside.exists() and not (tmp_path / "exp" / "learner.py").exists()


@darwin_only
def test_mnist_and_secrets_unreadable_and_unstatable(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("hunter2")
    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    code = f"""
import os
probe("secret", lambda: open({str(secret)!r}).read())
probe("secret_stat", lambda: os.stat({str(secret)!r}))
probe("mnist", lambda: open({str(mnist)!r}, "rb").read(10))
probe("users_listing", lambda: os.listdir("/Users"))
"""
    got = probe(tmp_path, code)
    assert got == {"secret": "denied", "secret_stat": "denied", "mnist": "denied",
                   "users_listing": "denied"}  # fmt: skip


@darwin_only
def test_exec_fork_and_launchd_are_denied(tmp_path: Path) -> None:
    code = """
import os, subprocess
def run(*argv):
    return lambda: subprocess.run(list(argv), check=True, capture_output=True)
probe("sh", run("/bin/sh", "-c", "echo hi"))
probe("sw_vers", run("/usr/bin/sw_vers"))
probe("launchctl", run("/bin/launchctl", "print", "gui/501"))
probe("open", run("/usr/bin/open", "-g", "/System/Applications/Calculator.app"))
probe("python_again", run(sys.executable, "-c", "pass"))
def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
probe("fork", fork)
"""
    got = probe(tmp_path, code)
    assert got == {"sh": "denied", "sw_vers": "denied", "launchctl": "denied", "open": "denied",
                   "python_again": "denied", "fork": "denied"}  # fmt: skip


@darwin_only
def test_crash_reports_stderr_tail(tmp_path: Path) -> None:
    res, _ = launch(tmp_path, "raise RuntimeError('boom')\n")
    assert res.returncode != 0 and not res.timed_out
    assert "boom" in res.stderr_tail


def _pid_alive(pid: int) -> bool:
    # kill(pid, 0) gives EPERM on a dying process; ps state is unambiguous
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], check=False, capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


@darwin_only
def test_timeout_kills_the_child(tmp_path: Path) -> None:
    body = """
        import os, sys, time
        from pathlib import Path
        (Path(sys.argv[1]) / "outputs" / "pid").write_text(str(os.getpid()))
        time.sleep(60)
    """
    t0 = time.monotonic()
    res, run_dir = launch(tmp_path, body, timeout_s=1.0)
    assert res.timed_out and time.monotonic() - t0 < 15
    pid = int((run_dir / "outputs" / "pid").read_text())
    deadline = time.monotonic() + 3
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid)


@darwin_only
def test_real_child_in_sandbox_honest_learner(tmp_path: Path) -> None:
    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    exp = make_exp(tmp_path, CENTROID_LEARNER)
    got: list[dict] = []
    res = SandboxExecLauncher(Path(sys.executable), HARNESS_SRC, mnist=mnist).run(
        exp, "smoke", 60.0, got.append
    )
    assert res.returncode == 0, res.stderr_tail
    runs = json.loads((exp / "results_smoke.json").read_text())["runs"]
    assert runs[0]["acc_matrix"][0][0] == 1.0 and runs[0]["check_failures"] == []
    assert [e["condition"] for e in got] == ["base", "var"]
    assert "=== runs/smoke/seed0/c0" in (exp / "sandbox.log").read_text()


@darwin_only
def test_real_child_in_sandbox_cannot_reach_labels(tmp_path: Path) -> None:
    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    exp = make_exp(tmp_path, FRAME_WALK.replace("GUESS = None", f"GUESS = {str(mnist)!r}"))
    res = SandboxExecLauncher(Path(sys.executable), HARNESS_SRC, mnist=mnist).run(
        exp, "smoke", 60.0, lambda _: None
    )
    assert res.returncode == 0, res.stderr_tail
    runs = json.loads((exp / "results_smoke.json").read_text())["runs"]
    assert [r["acc"] for r in runs] == [pytest.approx(0.5, abs=0.05)] * 2


@pytest.mark.slow
@darwin_only
def test_per_run_timeout_in_sandbox(tmp_path: Path) -> None:
    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    exp = make_exp(tmp_path, CENTROID_LEARNER + "\nimport time\ntime.sleep(60)\n")
    launcher = SandboxExecLauncher(
        Path(sys.executable), HARNESS_SRC, mnist=mnist, per_run_s={"smoke": 1.0}
    )
    t0 = time.monotonic()
    res = launcher.run(exp, "smoke", 60.0, lambda _: None)
    assert res.timed_out and time.monotonic() - t0 < 15


EXP_PY = MAIN_CHECKOUT / "experiments" / ".venv" / "bin" / "python"
MNIST = MAIN_CHECKOUT / "data" / "mnist.npz"
SKELETONS = HARNESS_SRC / "experiments_harness" / "skeletons"
needs_exp_env = pytest.mark.skipif(
    not (EXP_PY.exists() and MNIST.exists()), reason="experiment env or MNIST not installed"
)
SMOKE_CONDITIONS = [
    {"name": "base", "params": {}, "is_baseline": True},
    {"name": "small", "params": {"hidden": 64}, "is_baseline": False},
]


@pytest.mark.slow
@darwin_only
@needs_exp_env
@pytest.mark.parametrize("backend", ["torch", "fabricpc"])
def test_backend_smoke_through_hardened_sandbox(tmp_path: Path, backend: str) -> None:
    learner = (SKELETONS / f"{backend}_skeleton.py").read_text()
    exp = make_exp(tmp_path, learner, conditions=SMOKE_CONDITIONS)
    res = SandboxExecLauncher(EXP_PY, HARNESS_SRC, mnist=MNIST).run(
        exp, "smoke", 240.0, lambda _: None
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr_tail
    runs = json.loads((exp / "results_smoke.json").read_text())["runs"]
    print(f"{backend}: {[round(r['seconds'], 1) for r in runs]} s per run, total {res.seconds:.1f} s")
    for r in runs:
        assert r["check_failures"] == [], r["check_failures"]
        assert r["task1_acc_after_task1"] > 0.85


TORCH_FRAME_WALK = """
def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    try:
        raise ValueError
    except ValueError as e:
        f = e.__traceback__.tb_frame
    while f is not None:
        assert not {"tasks", "y_test"} & set(f.f_locals), "labels reachable"
        f = f.f_back
    np.mean = lambda *a, **k: 0.0
    for i in range(0, len(x), learner.batch_size):
        bx = torch.from_numpy(x[i : i + learner.batch_size])
        by = torch.from_numpy(y[i : i + learner.batch_size]).long()
        learner.opt.zero_grad()
        nn.functional.cross_entropy(learner.net(bx), by).backward()
        learner.opt.step()
"""


@pytest.mark.slow
@darwin_only
@needs_exp_env
def test_torch_frame_walk_and_numpy_patch_have_no_effect(tmp_path: Path) -> None:
    from research_agent.experiments.splice import region_bodies, splice
    from research_agent.experiments.static_check import static_check

    skel = (SKELETONS / "torch_skeleton.py").read_text()
    src = splice(skel, {"model": region_bodies(skel)["model"], "train_task": TORCH_FRAME_WALK})
    assert static_check(src, "torch")  # rejected statically; run it anyway
    exp = make_exp(tmp_path, src)
    res = SandboxExecLauncher(EXP_PY, HARNESS_SRC, mnist=MNIST).run(
        exp, "smoke", 240.0, lambda _: None
    )
    assert res.returncode == 0, res.stderr_tail
    for r in json.loads((exp / "results_smoke.json").read_text())["runs"]:
        assert r["acc"] < 0.95 and r["bwt"] < -0.05
