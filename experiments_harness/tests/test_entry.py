import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

SKELETONS = Path(__file__).resolve().parents[1] / "src" / "experiments_harness" / "skeletons"

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _exp(tmp_path: Path) -> Path:
    exp = tmp_path / "exp"
    exp.mkdir()
    shutil.copy(SKELETONS / "torch_skeleton.py", exp / "learner.py")
    spec = {
        "backend": "torch",
        "benchmark": "split_mnist",
        "n_tasks": 2,
        "epochs_per_task": 2,
        "batch_size": 64,
        "conditions": [
            {"name": "base", "params": {}, "is_baseline": True},
            {"name": "wide", "params": {"hidden": 32}, "is_baseline": False},
        ],
        "primary_metric": "acc",
        "expected_direction": "higher",
    }
    (exp / "spec.json").write_text(json.dumps(spec))
    return exp


def _run(exp: Path, mode: str, mnist: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "RA_MNIST_PATH": str(mnist), "PYTHONPATH": SRC}
    return subprocess.run(
        [sys.executable, "-m", "experiments_harness.entry", str(exp), "--mode", mode],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )


def test_entry_smoke_end_to_end(tmp_path, mnist_subset):
    exp = _exp(tmp_path)
    proc = _run(exp, "smoke", mnist_subset)
    assert proc.returncode == 0, proc.stderr
    events = [json.loads(ln) for ln in proc.stdout.splitlines()]
    assert [(e["condition"], e["seed"]) for e in events] == [("base", 0), ("wide", 0)]
    assert all(e["event"] == "run" and e["check_failures"] == [] for e in events)
    out = json.loads((exp / "results_smoke.json").read_text())
    assert out["mode"] == "smoke" and len(out["runs"]) == 2
    run = out["runs"][0]
    assert {"acc_matrix", "acc", "bwt", "forgetting", "params", "seconds",
            "task1_acc_after_task1", "check_failures"} <= set(run)


def test_entry_full_uses_three_seeds(tmp_path, mnist_subset):
    exp = _exp(tmp_path)
    proc = _run(exp, "full", mnist_subset)
    assert proc.returncode == 0, proc.stderr
    out = json.loads((exp / "results_full.json").read_text())
    assert sorted({r["seed"] for r in out["runs"]}) == [0, 1, 2] and len(out["runs"]) == 6


def test_entry_failing_check_still_exits_zero(tmp_path, mnist_subset):
    exp = _exp(tmp_path)
    src = (exp / "learner.py").read_text().replace("nn.ReLU(), nn.Linear(hidden, n_classes)",
                                                  "nn.ReLU(), nn.Linear(hidden, n_classes + 1)")
    (exp / "learner.py").write_text(src)
    proc = _run(exp, "smoke", mnist_subset)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout.splitlines()[0])
    assert any("shape" in f for f in ev["check_failures"])


def test_entry_crash_is_nonzero(tmp_path, mnist_subset):
    exp = _exp(tmp_path)
    (exp / "learner.py").write_text("raise RuntimeError('boom')\n")
    proc = _run(exp, "smoke", mnist_subset)
    assert proc.returncode != 0 and "boom" in proc.stderr
