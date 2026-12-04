"""Unit tests for metrics.py (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest

from metrics import certainty_equivalent


def test_certainty_equivalent_zero_vol():
    """With zero volatility, CER equals the annualised return exactly."""
    r = pd.Series([0.01] * 24)   # constant monthly return -> zero vol
    mu = (1.01 ** 12) - 1
    assert certainty_equivalent(r, gamma=5.0) == pytest.approx(mu, rel=1e-9)


def test_certainty_equivalent_matches_formula():
    """CER = mu - 0.5*gamma*sigma^2 on annualised return/vol, for an arbitrary series."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.01, 0.03, 60))
    from metrics import annualised_return, annualised_vol
    mu, sigma2 = annualised_return(r), annualised_vol(r) ** 2
    for gamma in (2.0, 5.0, 10.0):
        assert certainty_equivalent(r, gamma=gamma) == pytest.approx(mu - 0.5 * gamma * sigma2)


def test_certainty_equivalent_decreases_with_gamma():
    """Higher risk aversion penalises the same risky series more."""
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.01, 0.05, 60))
    cer_low = certainty_equivalent(r, gamma=2.0)
    cer_high = certainty_equivalent(r, gamma=10.0)
    assert cer_high < cer_low


def test_holm_and_bh_adjustments():
    from metrics import bh_adjust, holm_adjust
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(bh_adjust(p), [0.02, 0.04, 0.04, 0.02])
    assert (holm_adjust(p) >= bh_adjust(p)).all() and (bh_adjust(p) >= np.array(p)).all()


def test_average_drawdown_gap_of_identical_series_is_zero():
    from metrics import average_drawdown_diff_test
    R = pd.DataFrame(np.random.default_rng(1).normal(0.01, 0.05, (60, 3)))
    out = average_drawdown_diff_test(R, R, M=99)
    assert out["Diff"] == 0 and out["p-value"] == 1.0
