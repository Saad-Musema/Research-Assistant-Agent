import numpy as np
from experiments_harness.data import load_mnist, permuted_mnist, split_mnist


def _fake(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 784), dtype=np.float32)
    y = (np.arange(n) % 10).astype(np.int64)
    return x, y, x[:50].copy(), y[:50].copy()


def test_load_mnist_normalises_and_flattens(tmp_path):
    p = tmp_path / "m.npz"
    xi = np.random.default_rng(0).integers(0, 256, (12, 28, 28), dtype=np.uint8)
    np.savez(p, x_train=xi, y_train=np.arange(12) % 10, x_test=xi[:4], y_test=np.arange(4))
    xtr, ytr, xte, yte = load_mnist(p)
    assert xtr.shape == (12, 784) and xtr.dtype == np.float32
    assert 0.0 <= xtr.min() and xtr.max() <= 1.0
    assert xte.shape == (4, 784) and len(ytr) == 12 and len(yte) == 4


def test_split_mnist_pairs_and_labels():
    xtr, ytr, xte, yte = _fake()
    tasks = split_mnist(xtr, ytr, xte, yte)
    assert [t.task_id for t in tasks] == [0, 1, 2, 3, 4]
    for t, (a, b) in zip(tasks, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]):
        assert t.n_classes == 2
        assert set(np.unique(t.y_train)) == {0, 1} and set(np.unique(t.y_test)) == {0, 1}
        m = np.isin(ytr, (a, b))
        assert len(t.x_train) == m.sum()
        assert np.array_equal(t.y_train, (ytr[m] == b).astype(np.int32))
    assert len(split_mnist(xtr, ytr, xte, yte, n_tasks=3)) == 3


def test_permuted_task0_identity_and_seeded():
    xtr, ytr, xte, yte = _fake()
    a = permuted_mnist(xtr, ytr, xte, yte, n_tasks=3, seed=1)
    b = permuted_mnist(xtr, ytr, xte, yte, n_tasks=3, seed=1)
    c = permuted_mnist(xtr, ytr, xte, yte, n_tasks=3, seed=2)
    assert np.array_equal(a[0].x_train, xtr) and np.array_equal(a[0].x_test, xte)
    assert not np.array_equal(a[1].x_train, xtr)
    assert np.array_equal(a[1].x_train, b[1].x_train)
    assert not np.array_equal(a[1].x_train, c[1].x_train)
    assert a[1].n_classes == 10 and np.array_equal(a[1].y_train, ytr)
    assert np.allclose(np.sort(a[2].x_train[0]), np.sort(xtr[0]))
