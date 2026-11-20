import hashlib
import shutil
import subprocess
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_agent.config import Settings

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SIZE_BYTES = 11_490_434
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
_MNIST_SHAPES = {
    "x_train": (60000, 28, 28),
    "y_train": (60000,),
    "x_test": (10000, 28, 28),
    "y_test": (10000,),
}


@dataclass(frozen=True)
class ExperimentEnv:
    python: Path
    lock_hash: str
    mnist: Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_mnist(path: Path, *, expected_sha256: str = MNIST_SHA256) -> None:
    """Raise ValueError unless the file matches the pinned hash and array shapes."""
    digest = _sha256(path)
    if digest != expected_sha256:
        raise ValueError(f"mnist sha256 mismatch: {digest} != {expected_sha256}")
    with np.load(path, allow_pickle=False) as data:
        for key, shape in _MNIST_SHAPES.items():
            if key not in data.files or tuple(data[key].shape) != shape:
                raise ValueError(f"mnist array {key!r} has the wrong shape (want {shape})")


def _download_mnist(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(MNIST_URL, timeout=60) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        verify_mnist(tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _ensure_venv(experiments_dir: Path) -> Path:
    venv = experiments_dir / ".venv"
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True)
    lock = experiments_dir / "requirements.lock"
    subprocess.run(["uv", "pip", "install", "--python", str(python), "-r", str(lock)], check=True)
    return python


def setup_experiment_env(
    settings: Settings,
    *,
    approve_download: Callable[[str, int], bool],
    create_env: bool = True,
) -> ExperimentEnv:
    """Create the pinned experiment venv and fetch MNIST after explicit approval."""
    mnist = settings.mnist_path
    assert mnist is not None
    needs_download = True
    if mnist.exists():
        try:
            verify_mnist(mnist)
            needs_download = False
        except ValueError:
            mnist.unlink()
    if needs_download:
        if not approve_download(MNIST_URL, MNIST_SIZE_BYTES):
            raise RuntimeError("mnist download declined")
        _download_mnist(mnist)
    lock = settings.experiments_dir / "requirements.lock"
    lock_hash = _sha256(lock) if lock.exists() else ""
    python = (
        _ensure_venv(settings.experiments_dir)
        if create_env
        else settings.experiments_dir / ".venv" / "bin" / "python"
    )
    return ExperimentEnv(python=python, lock_hash=lock_hash, mnist=mnist)
