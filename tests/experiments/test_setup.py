import hashlib
from pathlib import Path

import numpy as np
import pytest

from research_agent.config import Settings
from research_agent.experiments.setup import (
    MNIST_URL,
    setup_experiment_env,
    verify_mnist,
)


def _write_npz(path: Path, train_shape=(60000, 28, 28), test_shape=(10000, 28, 28)) -> str:
    np.savez_compressed(
        path,
        x_train=np.zeros(train_shape, dtype=np.uint8),
        y_train=np.zeros(train_shape[0], dtype=np.uint8),
        x_test=np.zeros(test_shape, dtype=np.uint8),
        y_test=np.zeros(test_shape[0], dtype=np.uint8),
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mnist_verification_rejects_bad_hash_and_shape(tmp_path: Path) -> None:
    good = tmp_path / "good.npz"
    digest = _write_npz(good)
    verify_mnist(good, expected_sha256=digest)

    with pytest.raises(ValueError, match="sha256"):
        verify_mnist(good, expected_sha256="0" * 64)

    bad = tmp_path / "bad.npz"
    bad_digest = _write_npz(bad, train_shape=(100, 28, 28))
    with pytest.raises(ValueError, match="shape"):
        verify_mnist(bad, expected_sha256=bad_digest)


def test_setup_declined_download_leaves_no_file(tmp_settings: Settings) -> None:
    calls: list[tuple[str, int]] = []

    def decline(url: str, size: int) -> bool:
        calls.append((url, size))
        return False

    with pytest.raises(RuntimeError, match="declined"):
        setup_experiment_env(tmp_settings, approve_download=decline, create_env=False)
    assert calls and calls[0][0] == MNIST_URL
    assert tmp_settings.mnist_path is not None and not tmp_settings.mnist_path.exists()
