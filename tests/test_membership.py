"""Point-in-time membership: spells, validation, and eligibility in the backtest (synthetic)."""
import numpy as np
import pandas as pd
import pytest

import config as cfg
from backtest import Backtest
from data_loader import load_membership, membership_mask, validate_membership
from strategies import equal_weight, min_variance


def _spells(rows):
    df = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    df["start"], df["end"] = pd.to_datetime(df["start"]), pd.to_datetime(df["end"])
    return df.assign(index="nifty50")


def test_mask_start_inclusive_end_exclusive_and_reentry():
    sp = _spells([("A.NS", "2020-01-02", "2020-01-06"), ("A.NS", "2020-01-08", None),
                  ("B.NS", "2020-01-03", None)])
    dates = pd.bdate_range("2020-01-01", "2020-01-09")
    m = membership_mask(sp, dates, ["A.NS", "B.NS", "C.NS"])
    assert m["A.NS"].tolist() == [False, True, True, False, False, True, True]
    assert m["B.NS"].tolist() == [False, False, True, True, True, True, True]
    assert not m["C.NS"].any()                                    # never a member


def test_validation_flags_problems_and_reports_coverage():
    sp = _spells([("A.NS", "2020-01-01", None), ("B.NS", "2020-01-01", "2020-04-01"),
                  ("C.NS", "2020-03-02", None), ("C.NS", "2020-04-01", "2020-05-01"),   # overlap
                  ("D.NS", "2020-02-01", "2020-01-15")])                                # bad
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    prices = pd.DataFrame(1.0, index=dates, columns=["A.NS", "B.NS"])          # C, D: no prices
    out = validate_membership(sp, dates, expected=2, prices=prices)
    assert list(out["bad_spells"]["ticker"]) == ["D.NS"]
    assert out["overlaps"] == ["nifty50:C.NS"]
    # B leaves on 1 Apr but C joined on 2 Mar: March has three members; D's bad spell never counts
    assert [d.strftime("%Y-%m") for d in out["wrong_size"].index] == ["2020-03"]
    assert 0 < out["coverage"] < 1


def test_empty_membership_file_fails_loudly(tmp_path):
    (tmp_path / "nifty50.csv").write_text("ticker,start,end\n")
    with pytest.raises(RuntimeError):
        load_membership(files=["nifty50.csv"], directory=tmp_path)


def test_load_membership_reads_spells(tmp_path):
    (tmp_path / "nifty50.csv").write_text("ticker,start,end\nA.NS,2020-01-01,\nB.NS,2020-01-01,2021-01-01\n")
    sp = load_membership(files=["nifty50.csv"], directory=tmp_path)
    assert list(sp["ticker"]) == ["A.NS", "B.NS"] and sp["end"].isna().tolist() == [True, False]
    assert set(sp["index"]) == {"nifty50"}


def _prices():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=400)
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.015, (400, 4)), 0)), index=dates,
                        columns=[f"S{i}.NS" for i in range(4)])


def test_backtest_uses_only_members_at_each_date(monkeypatch):
    prices = _prices()
    for k, v in {"START_DATE": str(prices.index[0].date()), "END_DATE": str(prices.index[-1].date()),
                 "OOS_START": str(prices.index[0].date())}.items():
        monkeypatch.setattr(cfg, k, v)
    joins = prices.index[320]                                  # S3 joins the index late
    sp = _spells([("S0.NS", "2010-01-01", None), ("S1.NS", "2010-01-01", None),
                  ("S2.NS", "2010-01-01", None), ("S3.NS", joins, None)])
    members = membership_mask(sp, prices.index, prices.columns)
    pairs = [("MinVar vs EW", min_variance, equal_weight)]
    bt = Backtest(prices, pairs, use_cache=False, members=members)
    W = bt.weights["equal_weight"]
    before, after = W.index[W.index < joins], W.index[W.index >= joins]
    assert len(before) and len(after)
    assert (W.loc[before, "S3.NS"] == 0).all()                 # not a member yet: never held
    assert (W.loc[after, "S3.NS"] > 0).all()
    assert np.allclose(W.loc[before].sum(axis=1), 1.0)
    plain = Backtest(prices, pairs, use_cache=False)
    assert (plain.weights["equal_weight"].loc[before, "S3.NS"] > 0).all()   # without PIT it is held
    assert plain._cache_key() != bt._cache_key()
