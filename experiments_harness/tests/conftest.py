import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SKELETONS = Path(__file__).resolve().parents[1] / "src" / "experiments_harness" / "skeletons"


@pytest.fixture(scope="session")
def mnist_subset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Small npz in the real mnist.npz layout (first 3000 train / 1000 test rows)."""
    src = os.environ.get("RA_MNIST_PATH", "")
    if not src or not Path(src).is_file():
        pytest.skip("RA_MNIST_PATH not set to a local mnist.npz")
    with np.load(src, allow_pickle=False) as d:
        out = tmp_path_factory.mktemp("mnist") / "mnist_small.npz"
        np.savez(
            out,
            x_train=d["x_train"][:3000],
            y_train=d["y_train"][:3000],
            x_test=d["x_test"][:1000],
            y_test=d["y_test"][:1000],
        )
    return out
