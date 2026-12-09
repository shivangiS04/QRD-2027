"""Universe definition, eligibility window and India VIX alignment (synthetic data, no network)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config as cfg
from backtest import Backtest
from robustness import volatility_proxies


def test_universe_lists():
    assert len(set(cfg.NIFTY50_TICKERS)) == 50
    n100 = cfg.NIFTY50_TICKERS + cfg.NIFTY_NEXT50_TICKERS
    assert len(set(n100)) == 100
    assert cfg.TICKERS == (cfg.NIFTY50_TICKERS if cfg.UNIVERSE == "nifty50" else n100)


def _bare_backtest(prices):
    bt = Backtest.__new__(Backtest)          # skip weight computation; test the window only
    bt.prices = prices
    bt.returns = prices.pct_change(fill_method=None).iloc[1:]
    bt.tickers = list(prices.columns)
    bt.members = None                        # no point-in-time filter
    return bt


def test_recent_listing_does_not_shorten_window():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=400)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 4)), axis=0)),
                          index=dates, columns=list("ABCD"))
    prices.iloc[:270, 3] = np.nan            # D listed ~130 days before the last date
    bt = _bare_backtest(prices)
    elig, window = bt._eligible_window(dates[-1])
    assert "D" not in elig
    assert len(window) >= cfg.MIN_OBS and len(window) == cfg.COV_WINDOW


def test_india_vix_aligned_without_lookahead():
    dates = pd.bdate_range("2010-01-01", periods=80)
    rets = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (80, 3)), index=dates)
    vix = pd.Series(np.arange(80, dtype=float) + 10, index=dates).iloc[::2]   # every other day
    out = volatility_proxies(SimpleNamespace(returns=rets), None, vix)
    # Day 1 has no VIX print: it must carry day 0's value (decimal units), never day 2's.
    assert out["india_vix"].iloc[1] == vix.iloc[0] / 100
    assert out["india_vix"].iloc[2] == vix.iloc[1] / 100


def test_price_cache_refreshed_when_tickers_change(tmp_path, monkeypatch):
    import data_loader
    dates = pd.bdate_range("2020-01-01", periods=5)
    stale = pd.DataFrame(1.0, index=dates, columns=["OLD.NS"])
    fresh = pd.DataFrame(1.0, index=dates, columns=cfg.TICKERS)
    monkeypatch.setattr(cfg, "PRICES_CACHE", tmp_path / "prices.parquet")
    monkeypatch.setattr(cfg, "START_DATE", "2020-01-01")
    stale.to_parquet(cfg.PRICES_CACHE)
    monkeypatch.setattr(data_loader, "download_prices", lambda: fresh)
    monkeypatch.setattr(data_loader, "clean_prices", lambda p: p)
    assert list(data_loader.load_prices().columns) == list(cfg.TICKERS)
