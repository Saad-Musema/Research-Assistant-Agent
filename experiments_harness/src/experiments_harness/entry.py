"""`python -m experiments_harness.entry <exp_dir> --mode smoke|full`."""

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from .checks import run_checks
from .data import load_mnist, make_tasks
from .harness import Limits, run_condition

FULL_SEEDS = (0, 1, 2)
SMOKE_SEEDS = (0,)


def _load_learner(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("exp_learner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(exp_dir: str | Path, mode: str = "full") -> dict[str, Any]:
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be smoke or full, got {mode!r}")
    exp = Path(exp_dir)
    spec = json.loads((exp / "spec.json").read_text())
    mnist = load_mnist(os.environ["RA_MNIST_PATH"])
    learner_mod = _load_learner(exp / "learner.py")
    smoke = mode == "smoke"
    epochs = 1 if smoke else int(spec["epochs_per_task"])
    runs: list[dict[str, Any]] = []
    for seed in SMOKE_SEEDS if smoke else FULL_SEEDS:
        tasks = make_tasks(spec["benchmark"], mnist, int(spec["n_tasks"]), seed)
        for cond in spec["conditions"]:
            condition = {**cond, "batch_size": int(spec["batch_size"]), "epochs_per_task": epochs}
            result = run_condition(
                learner_mod.build, tasks, condition, seed, epochs_per_task=epochs, limits=Limits()
            )
            result.check_failures = list(
                dict.fromkeys(
                    result.check_failures + run_checks(result, cond, spec["benchmark"], smoke)
                )
            )
            run = {"condition": cond["name"], "seed": seed, **asdict(result)}
            runs.append(run)
            print(
                json.dumps(
                    {
                        "event": "run",
                        "condition": cond["name"],
                        "seed": seed,
                        "seconds": result.seconds,
                        "acc": result.acc,
                        "check_failures": result.check_failures,
                    }
                ),
                flush=True,
            )
    out = {"mode": mode, "runs": runs}
    target = exp / f"results_{mode}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(target)
    return out


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="experiments_harness.entry")
    ap.add_argument("exp_dir")
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = ap.parse_args(argv)
    main(args.exp_dir, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
