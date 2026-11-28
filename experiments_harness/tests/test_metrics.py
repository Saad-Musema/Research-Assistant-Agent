import numpy as np
import pytest

from experiments_harness import metrics

R = [[0.9, 0, 0], [0.7, 0.95, 0], [0.6, 0.8, 0.97]]


def test_acc_bwt_forgetting_known_answer():
    assert metrics.acc(R) == pytest.approx(0.79)
    assert metrics.bwt(R) == pytest.approx(-0.225)
    assert metrics.forgetting(R) == pytest.approx(0.225)


def test_single_task_has_zero_bwt_and_forgetting():
    assert metrics.bwt([[0.9]]) == 0.0
    assert metrics.forgetting([[0.9]]) == 0.0
    assert metrics.acc([[0.9]]) == pytest.approx(0.9)


def test_nan_propagates():
    r = np.array(R, dtype=float)
    r[2][0] = np.nan
    assert np.isnan(metrics.acc(r))
    assert np.isnan(metrics.bwt(r))
    assert np.isnan(metrics.forgetting(r))


def test_forgetting_ignores_unevaluated_upper_triangle():
    r = np.array(R, dtype=float)
    r[0][1] = r[0][2] = r[1][2] = np.nan
    assert metrics.forgetting(r) == pytest.approx(0.225)
    assert metrics.bwt(r) == pytest.approx(-0.225)
