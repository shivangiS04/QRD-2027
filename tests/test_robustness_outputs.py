"""Bootstrap confidence intervals and transaction-cost sensitivity."""
import numpy as np
import pandas as pd

import config as cfg
from generate_tables import bootstrap_ci
from metrics import sharpe_ratio
from robustness import cost_sensitivity


def test_bootstrap_ci_of_constant_series_is_the_constant():
    lo, hi = bootstrap_ci(pd.Series(np.full(60, 0.01)), np.mean, n_boot=200)
    assert np.isclose(lo, 0.01) and np.isclose(hi, 0.01)


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    x = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, 200))
    lo, hi = bootstrap_ci(x, np.mean, n_boot=500)
    assert lo < x.mean() < hi
    assert bootstrap_ci(x, np.mean, n_boot=500) == (lo, hi)
    narrow_lo, narrow_hi = bootstrap_ci(x, np.mean, n_boot=500, ci=0.5)
    assert lo < narrow_lo < narrow_hi < hi


def test_cost_sensitivity_deducts_half_round_trip_times_turnover():
    months = pd.date_range("2020-01-31", periods=48, freq="ME")
    rng = np.random.default_rng(0)
    gross = pd.Series(rng.normal(0.012, 0.04, 48), index=months)
    turnover = pd.Series(rng.uniform(0.1, 0.5, 48), index=months)
    key = ("MinVar vs EW", "Gate-R")
    grid = (0.0, cfg.TC_ROUNDTRIP, 0.02)

    out = cost_sensitivity({"gross": {key: gross}, "turnover": {key: turnover}}, cost_grid=grid)

    assert out[["Pair", "Variant"]].values.tolist() == [list(key)]
    values = [out.loc[0, f"Net Sharpe (TC={tc:.3%})"] for tc in grid]
    expected = [sharpe_ratio((1 + gross) * (1 - turnover * tc / 2) - 1) for tc in grid]
    assert np.allclose(values, expected)
    assert np.isclose(values[0], sharpe_ratio(gross))
    assert values[0] > values[1] > values[2]


def test_cost_sensitivity_uses_the_common_period():
    """A variant that starts later (Gate-P) must not be scored on fewer months than the rest."""
    months = pd.date_range("2020-01-31", periods=48, freq="ME")
    rng = np.random.default_rng(1)
    full = pd.Series(rng.normal(0.01, 0.04, 48), index=months)
    late = full.iloc[12:]
    res = {"gross": {("P", "Aggressive"): full, ("P", "Gate-P"): late},
           "turnover": {("P", "Aggressive"): full * 0 + 0.2, ("P", "Gate-P"): late * 0 + 0.2}}
    out = cost_sensitivity(res, cost_grid=(0.0,)).set_index("Variant")["Net Sharpe (TC=0.000%)"]
    assert np.isclose(out["Aggressive"], sharpe_ratio(full.iloc[12:]))
    assert np.isclose(out["Aggressive"], out["Gate-P"])
