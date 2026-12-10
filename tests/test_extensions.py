"""Robustness extensions: turnover-aware gates, cost model, time-varying rf (synthetic)."""
import numpy as np
import pandas as pd
import pytest

import config as cfg
import robustness
from backtest import Backtest
from data_loader import load_rf_series
from disagreement_gate import band_delta, smooth_delta
from strategies import equal_weight, min_variance


def test_smooth_delta():
    d = np.array([np.nan, 0.8, 0.4, 0.6])
    np.testing.assert_allclose(smooth_delta(d, 0.0)[1:], d[1:])          # λ = 0: no smoothing
    np.testing.assert_allclose(smooth_delta(d, 0.5), [np.nan, 0.8, 0.6, 0.6])
    assert np.isnan(smooth_delta(d, 0.5)[0])


def test_band_delta():
    d = [0.80, 0.83, 0.70, 0.74, 0.76, 0.90]
    np.testing.assert_allclose(band_delta(d, 0.05), [0.80, 0.80, 0.70, 0.70, 0.76, 0.90])


@pytest.mark.parametrize("fn,arg", [(smooth_delta, 0.75), (band_delta, 0.1)])
def test_turnover_aware_gates_never_move_delta_more(fn, arg):
    """Total variation of δ (its contribution to turnover) can only fall."""
    d = np.random.default_rng(0).uniform(0, 1, 200)
    assert np.abs(np.diff(fn(d, arg))).sum() <= np.abs(np.diff(d)).sum() + 1e-12


def test_full_cost_schedule():
    assert cfg.COST_BUY_FULL == pytest.approx(0.00154, abs=2e-6)
    assert cfg.COST_SELL_FULL == pytest.approx(0.00139, abs=2e-6)
    assert cfg.COST_BUY_FULL + cfg.COST_SELL_FULL > cfg.TC_ROUNDTRIP


def _bt(monkeypatch):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-01", periods=500)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.015, (500, 5)), 0)), index=dates,
                          columns=[f"S{i}.NS" for i in range(5)])
    for k, v in {"START_DATE": str(dates[0].date()), "END_DATE": str(dates[-1].date()),
                 "OOS_START": str(dates[0].date()), "BOOT_B": 20, "N_JOBS": 1}.items():
        monkeypatch.setattr(cfg, k, v)
    return Backtest(prices, [("MinVar vs EW", min_variance, equal_weight)], use_cache=False, lookback=3)


def test_flat_cost_vectors_reproduce_default_simulation(monkeypatch):
    bt = _bt(monkeypatch)
    W = bt.blend("min_variance", "equal_weight", pd.Series(0.7, index=bt.sim_dates))
    half = np.full(len(bt.tickers), cfg.TC_ROUNDTRIP / 2)
    pd.testing.assert_series_equal(bt.simulate(W)["net"], bt.simulate(W, costs=(half, half))["net"])
    assert (bt.simulate(W, costs=(2 * half, 2 * half))["net"] <= bt.simulate(W)["net"]).all()


def test_extension_tables(monkeypatch):
    bt = _bt(monkeypatch)
    res = bt.run_full()
    start = bt.sim_dates[3]
    ta = robustness.run_turnover_aware(bt, start)
    assert set(ta["rule"]) == {"Gate-R", "Matched (hindsight)", "EWMA lambda=0.5", "EWMA lambda=0.75",
                               "Band 0.05", "Band 0.1"}
    vs = robustness.run_v_scale(bt, start).set_index("kappa")
    plain = robustness.sharpe_ratio(bt.run_gate_r("MinVar vs EW")["net"].loc[start:])
    assert vs.loc[1.0, "net_sharpe"] == pytest.approx(plain)                    # κ = 1 is Gate-R
    assert vs.loc[1.25, "mean_delta"] <= vs.loc[1.0, "mean_delta"]              # more noise, less trust
    fc = robustness.run_full_costs(bt, res, start)
    assert len(fc) == len(cfg.VARIANTS) and fc.filter(like="full costs").notna().all().all()


def test_bootstrap_size_check(monkeypatch):
    bt = _bt(monkeypatch)
    bt.run_full()
    out = robustness.bootstrap_size_check(bt).iloc[0]
    assert out["B"] == cfg.BOOT_B and 0 <= out["se_delta"] <= 0.5 and np.isfinite(out["mean_delta"])
    # identical halves carry no resampling noise, so the estimated Monte Carlo error is zero
    bt.boot = {t: {k: np.vstack([w[: len(w) // 2]] * 2) for k, w in d.items()} for t, d in bt.boot.items()}
    assert robustness.bootstrap_size_check(bt)["se_delta"].iloc[0] == 0


def test_rf_series_uses_rate_known_at_month_start(tmp_path):
    f = tmp_path / "rf.csv"
    pd.DataFrame({"date": ["2020-01-10", "2020-01-31", "2020-02-14", "2020-04-30"],
                  "rate": [5.0, 6.0, 7.0, 8.0]}).to_csv(f, index=False)
    rf = load_rf_series(f)
    to_annual = lambda m: (1 + rf[pd.Period(m, "M")]) ** 12 - 1  # noqa: E731
    assert to_annual("2020-02") == pytest.approx(0.06)   # January's last rate applies in February
    assert to_annual("2020-03") == pytest.approx(0.07)
    assert to_annual("2020-04") == pytest.approx(0.07)   # March had no print: carried forward
    assert to_annual("2020-05") == pytest.approx(0.08)
    assert pd.Period("2020-01", "M") not in rf.index      # nothing known before January
    assert load_rf_series(tmp_path / "missing.csv") is None


def test_constant_rf_series_reproduces_constant_sharpe():
    idx = pd.date_range("2010-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(1)
    res = {"net": {("P", v): pd.Series(rng.normal(0.01, 0.04, 60), index=idx) for v in ("A", "B")}}
    rf = pd.Series(cfg.RF_MONTHLY, index=pd.period_range("2009-12", "2015-12", freq="M"))
    out = robustness.rf_timevarying(res, rf, idx[0])
    np.testing.assert_allclose(out["SR (constant rf)"], out["SR (time-varying rf)"])
