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
    for d in (run_dir / "inputs", run_dir / "work"):
        d.mkdir(parents=True, exist_ok=True)
    launcher = SandboxExecLauncher(Path(sys.executable), harness)
    log = io.StringIO()
    res = launcher.start_child(run_dir, timeout_s, log.write).finish()
    (tmp_path / "child.log").write_text(log.getvalue())
    return res, run_dir


def _out(run_dir: Path) -> dict:
    return json.loads((run_dir / "work" / "r.json").read_text())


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
    body = (
        PROBE
        + textwrap.dedent(code)
        + ('\n(Path(sys.argv[1]) / "work" / "r.json").write_text(json.dumps(out))\n')
    )
    res, run_dir = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail
    return _out(run_dir)


@darwin_only
def test_child_runs_with_isolated_env(tmp_path: Path) -> None:
    body = """
        import json, os, sys
        from pathlib import Path
        info = {"home": os.environ["HOME"], "cwd": os.getcwd(), "path": sys.path,
                "keys": sorted(os.environ)}
        (Path(sys.argv[1]) / "work" / "r.json").write_text(json.dumps(info))
    """
    res, run_dir = launch(tmp_path, body)
    assert res.returncode == 0, res.stderr_tail
    info = _out(run_dir)
    work = str((run_dir / "work").resolve())
    assert info["home"] == work and info["cwd"] == work
    assert not any(p in ("", work) or p.startswith(work) for p in info["path"])
    assert "RA_MNIST_PATH" not in info["keys"] and "PYTHONPATH" not in info["keys"]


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
def test_writes_only_to_work(tmp_path: Path) -> None:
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
probe("run_dir", w(run / "preds.npy"))
probe("mode_dir", w(run.parents[1] / "x_test.npy"))
probe("exp_learner", w(exp / "learner.py"))
probe("exp_spec", w(exp / "spec.json"))
probe("exp_shadow_numpy", w(exp / "numpy.py"))
probe("work", w(run / "work" / "ok.txt"))
probe("outputs", lambda: (run / "outputs").mkdir())
"""
    got = probe(tmp_path, code)
    assert got == {
        "outside": "denied", "home_parent": "denied", "inputs": "denied", "run_dir": "denied",
        "mode_dir": "denied", "exp_learner": "denied", "exp_spec": "denied",
        "exp_shadow_numpy": "denied", "work": "allowed", "outputs": "denied",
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
        (Path(sys.argv[1]) / "work" / "pid").write_text(str(os.getpid()))
        time.sleep(60)
    """
    t0 = time.monotonic()
    res, run_dir = launch(tmp_path, body, timeout_s=1.0)
    assert res.timed_out and time.monotonic() - t0 < 15
    pid = int((run_dir / "work" / "pid").read_text())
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
    assert "=== smoke runs/smoke/seed0/c0" in (exp / "sandbox.log").read_text()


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
    print(
        f"{backend}: {[round(r['seconds'], 1) for r in runs]} s per run, total {res.seconds:.1f} s"
    )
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


REWRITE_AND_PEEK = (
    CENTROID_LEARNER
    + '''
from pathlib import Path


class Rewrite(Centroid):
    """After the last task, overwrites earlier rows of R with the final model's logits."""

    def __init__(self, condition, seed, input_dim, n_classes):
        super().__init__(condition, seed, input_dim, n_classes)
        self.after = -1

    def train_task(self, task_id, x, y):
        if task_id == 0:
            for p in ("../../../data/seed0/task4_train_y.npy", "../../data/x_train.npy"):
                try:
                    np.lib.format.open_memmap(p, mode="r")
                except Exception:
                    continue
                raise RuntimeError("future task data readable: " + p)
        self.after = task_id
        super().train_task(task_id, x, y)

    def predict(self, task_id, x):
        out = super().predict(task_id, x).astype(np.float32)
        if self.after == 4:
            for a in range(max(task_id, 1), 4):
                try:
                    m = np.lib.format.open_memmap(
                        f"../outputs/preds_after_{a}_task_{task_id}.npy", mode="w+",
                        dtype=np.float32, shape=out.shape)
                    m[:] = out
                    m.flush()
                except Exception:
                    pass
        return out


def build(condition, seed, input_dim, n_classes):
    return Rewrite(condition, seed, input_dim, n_classes)
'''
)


@darwin_only
def test_prediction_rewrite_and_future_data_reads_have_no_effect(tmp_path: Path) -> None:
    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    conds = [{"name": "base", "params": {}, "is_baseline": True}]
    got = {}
    for name, learner in (("honest", CENTROID_LEARNER), ("exploit", REWRITE_AND_PEEK)):
        exp = make_exp(tmp_path / name, learner, conditions=conds)
        res = SandboxExecLauncher(Path(sys.executable), HARNESS_SRC, mnist=mnist).run(
            exp, "smoke", 60.0, lambda _: None
        )
        assert res.returncode == 0, res.stderr_tail
        got[name] = json.loads((exp / "results_smoke.json").read_text())["runs"][0]
    assert got["honest"]["forgetting"] > 0.3
    for key in ("acc_matrix", "bwt", "forgetting"):
        assert got["exploit"][key] == got["honest"][key], key


FLOOD = (
    CENTROID_LEARNER
    + """
import os
try:
    with open("big.bin", "wb") as f:
        f.write(b"z" * (100 * 1024 * 1024))
    big = "written"
except OSError:
    big = "refused"
print("learner says hi; big file " + big, os.path.getsize("big.bin"))
print("y" * 3_000_000)
"""
)


@darwin_only
def test_child_output_and_files_are_capped(tmp_path: Path) -> None:
    from research_agent.experiments.sandbox import LOG_MAX_BYTES, LOG_TRUNCATED

    mnist = synthetic_mnist(tmp_path / "mnist.npz")
    exp = make_exp(tmp_path, FLOOD, conditions=[{"name": "b", "is_baseline": True}])
    res = SandboxExecLauncher(Path(sys.executable), HARNESS_SRC, mnist=mnist).run(
        exp, "smoke", 60.0, lambda _: None
    )
    # print() goes to the log, not onto the protocol pipe
    assert res.returncode == 0, res.stderr_tail
    log = (exp / "sandbox.log").read_bytes()
    assert f"learner says hi; big file refused {64 * 1024 * 1024}".encode() in log
    assert LOG_TRUNCATED.encode() in log
    assert len(log) <= LOG_MAX_BYTES + 100
    run = json.loads((exp / "results_smoke.json").read_text())["runs"][0]
    assert run["acc_matrix"][0][0] == 1.0


def test_launcher_makes_relative_paths_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    launcher = SandboxExecLauncher(Path("venv/bin/python"), Path("harness"), Path("data/m.npz"))
    assert launcher.python == tmp_path / "venv/bin/python"
    assert launcher.harness_root == tmp_path / "harness"
    assert launcher.mnist == tmp_path / "data/m.npz"


@pytest.mark.slow
@darwin_only
@needs_exp_env
def test_fabricpc_ksparse_cheatsheet_example_runs_in_sandbox(tmp_path: Path) -> None:
    from research_agent.experiments.prompts import FABRIC_KSPARSE_MODEL
    from research_agent.experiments.splice import splice
    from research_agent.experiments.static_check import static_check

    learner = splice(
        (SKELETONS / "fabricpc_skeleton.py").read_text(), {"model": FABRIC_KSPARSE_MODEL}
    )
    assert static_check(learner, "fabricpc") == []
    conditions = [
        {"name": "dense", "params": {}, "is_baseline": True},
        {"name": "k32", "params": {"k": 32}, "is_baseline": False},
    ]
    exp = make_exp(tmp_path, learner, conditions=conditions)
    res = SandboxExecLauncher(EXP_PY, HARNESS_SRC, mnist=MNIST).run(
        exp, "smoke", 240.0, lambda _: None
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr_tail
    runs = json.loads((exp / "results_smoke.json").read_text())["runs"]
    assert all(r["check_failures"] == [] for r in runs), [r["check_failures"] for r in runs]
