"""Out-of-sample variance tests (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest

from metrics import average_vol_diff_test, ledoit_wolf_variance_test


def test_identical_series_give_zero_statistic():
    r = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, 200))
    log_ratio, z, p = ledoit_wolf_variance_test(r, r.copy())
    assert log_ratio == 0 and z == 0 and p == pytest.approx(1.0)


def test_detects_a_real_variance_difference():
    rng = np.random.default_rng(1)
    common = rng.normal(0, 0.04, 240)
    a = common + rng.normal(0, 0.01, 240)          # low-risk portfolio
    b = 1.5 * common + rng.normal(0, 0.01, 240)    # same factor, 1.5x the exposure
    log_ratio, z, p = ledoit_wolf_variance_test(a, b)
    assert log_ratio < 0 and z < 0 and p < 0.001
    assert ledoit_wolf_variance_test(b, a)[1] == pytest.approx(-z)   # antisymmetric


def test_size_under_the_null_is_close_to_nominal():
    """Equal variances, correlated series: rejection rate at 5% stays near 5%."""
    rejections = []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        common = rng.normal(0, 0.04, 212)
        a = common + rng.normal(0, 0.02, 212)
        b = common + rng.normal(0, 0.02, 212)
        rejections.append(ledoit_wolf_variance_test(a, b)[2] < 0.05)
    assert 0.02 <= np.mean(rejections) <= 0.10


def test_average_vol_gap_of_identical_frames_is_zero():
    R = pd.DataFrame(np.random.default_rng(2).normal(0.01, 0.05, (60, 3)))
    out = average_vol_diff_test(R, R, M=99)
    assert out["Diff"] == 0 and out["p-value"] == 1.0 and out["CI Low"] == out["CI High"] == 0
