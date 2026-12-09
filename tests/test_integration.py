"""End-to-end integration test on small synthetic data (no network, no cache reuse)."""
import numpy as np
import pandas as pd

import config as cfg
from backtest import Backtest
import robustness
from strategies import equal_weight, min_variance


def _synthetic_prices(n_assets: int = 5, n_days: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    log_ret = rng.normal(0.0003, 0.015, (n_days, n_assets))
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(prices, index=dates, columns=[f"S{i}.NS" for i in range(n_assets)])


def test_full_backtest_runs(monkeypatch):
    """A small synthetic backtest completes and produces every run_full() key with
    valid (finite, long-only, sum-to-one) weights and delta in [0, 1]."""
    prices = _synthetic_prices()
    monkeypatch.setattr(cfg, "START_DATE", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "END_DATE", str(prices.index[-1].date()))
    monkeypatch.setattr(cfg, "OOS_START", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "BOOT_B", 20)   # keep the bootstrap fast for a unit test
    monkeypatch.setattr(cfg, "N_JOBS", 1)

    pairs = [("MinVar vs EW", min_variance, equal_weight)]
    # lookback is a constructor default bound at import time, so patching cfg.LOOKBACK_H
    # would have no effect: pass a short one so Gate-P is defined on this sample.
    bt = Backtest(prices, pairs, use_cache=False, lookback=3)
    res = bt.run_full()

    for key in ("net", "gross", "turnover", "daily_net", "weights", "gate", "gate_r",
                "fallbacks", "n_assets"):
        assert key in res, f"missing run_full() key: {key}"

    for v in cfg.VARIANTS:
        key = ("MinVar vs EW", v)
        assert key in res["net"], f"missing variant: {v}"
        assert len(res["net"][key]) > 0

        W = res["weights"][key]
        assert np.isfinite(W.values).all()
        assert (W.values >= -1e-9).all()                      # long-only
        row_sums = W.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)

    gate_r = res["gate_r"]["MinVar vs EW"]["delta"].dropna()
    assert len(gate_r) > 0
    assert gate_r.between(0, 1).all()

    gate_p = res["gate"]["MinVar vs EW"]["delta"].dropna()
    if len(gate_p):   # may be entirely NaN: the synthetic sample is far shorter than LOOKBACK_H
        assert gate_p.between(0, cfg.DELTA_MAX).all()


def test_empty_variant_no_crash(monkeypatch):
    """A lookback longer than the sample leaves Gate-P with no live months: it returns
    empty results while the other variants still run."""
    prices = _synthetic_prices()
    monkeypatch.setattr(cfg, "START_DATE", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "END_DATE", str(prices.index[-1].date()))
    monkeypatch.setattr(cfg, "OOS_START", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "BOOT_B", 20)
    monkeypatch.setattr(cfg, "N_JOBS", 1)

    pair = "MinVar vs EW"
    bt = Backtest(prices, [(pair, min_variance, equal_weight)], use_cache=False, lookback=100)
    res = bt.run_full()

    for key in ("net", "gross", "turnover", "daily_net", "weights"):
        assert res[key][(pair, "Gate-P")].empty, key
    for v in cfg.VARIANTS:
        if v != "Gate-P":
            assert not res["net"][(pair, v)].empty, v


def _small_setup(monkeypatch, tmp_path):
    prices = _synthetic_prices()
    monkeypatch.setattr(cfg, "START_DATE", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "END_DATE", str(prices.index[-1].date()))
    monkeypatch.setattr(cfg, "OOS_START", str(prices.index[0].date()))
    monkeypatch.setattr(cfg, "BOOT_B", 20)
    monkeypatch.setattr(cfg, "N_JOBS", 1)
    monkeypatch.setattr(cfg, "WEIGHTS_CACHE", tmp_path / "weights_cache.pkl")
    monkeypatch.setattr(cfg, "BOOT_CACHE", tmp_path / "bootstrap_cache.pkl")
    return prices


def test_no_cache_written_without_use_cache(monkeypatch, tmp_path):
    """use_cache=False must not overwrite data/ caches (a test run once replaced them)."""
    prices = _small_setup(monkeypatch, tmp_path)
    bt = Backtest(prices, [("MinVar vs EW", min_variance, equal_weight)], use_cache=False, lookback=3)
    bt.run_gate_r("MinVar vs EW")
    assert not cfg.WEIGHTS_CACHE.exists() and not cfg.BOOT_CACHE.exists()


def test_block_length_sensitivity(monkeypatch, tmp_path):
    prices = _small_setup(monkeypatch, tmp_path)
    block_before = cfg.BOOT_BLOCK
    bt = Backtest(prices, [("MinVar vs EW", min_variance, equal_weight)], use_cache=False, lookback=3)
    out = robustness.run_block_length_sensitivity(bt, grid=[5, 10])
    assert list(out.index) == ["MinVar vs EW"]
    assert sorted(out["mean_delta"].columns) == [5, 10]
    assert out["mean_delta"].stack().between(0, 1).all()
    assert np.isfinite(out["gate_r_net_sharpe"].values).all()
    assert cfg.BOOT_BLOCK == block_before and bt.use_cache is False
    assert not cfg.BOOT_CACHE.exists()


def test_bootstrap_fallbacks_are_counted():
    """Resamples where an optimiser falls back to 1/N are counted, since they inflate V.
    With every stock losing money, max_sharpe has no positive excess mean in any resample."""
    from backtest import _bootstrap_weights
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=252)
    window = pd.DataFrame(rng.normal(-0.01, 0.005, (252, 6)), index=dates)
    B = 10
    _, weights, fallbacks = _bootstrap_weights((dates[-1], window, ["max_sharpe", "min_variance"], B, 20, 1))
    assert fallbacks == {"max_sharpe": B, "min_variance": 0}
    np.testing.assert_allclose(weights["max_sharpe"], 1 / 6)


def test_run_full_reports_bootstrap_fallbacks(monkeypatch, tmp_path):
    prices = _small_setup(monkeypatch, tmp_path)
    bt = Backtest(prices, [("MinVar vs EW", min_variance, equal_weight)], use_cache=False, lookback=3)
    bf = bt.run_full()["boot_fallbacks"]
    assert list(bf.columns) == ["min_variance"] and list(bf.index) == bt.sim_dates
    assert bf.values.min() >= 0 and bf.values.max() <= cfg.BOOT_B
