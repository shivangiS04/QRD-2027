"""Trust validation: does δ_t forecast next month's realised risk advantage? (synthetic)"""
import numpy as np
import pandas as pd

from robustness import trust_validation


def _fake_results(link: float, n_months: int = 120, seed: int = 0) -> dict:
    """One pair. Next month the aggressive portfolio's daily vol is σ_R·exp(−link·δ_t),
    so the true slope of log(RV_R/RV_A) on δ_t is 2·link (0 when link = 0)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-01", periods=21 * (n_months + 1))
    month_ends = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    t_dates = pd.DatetimeIndex(month_ends.values[:-1])
    delta = pd.Series(rng.uniform(0, 1, len(t_dates)), index=t_dates)
    vol_a = pd.Series(0.01 * np.exp(-link * delta.values), index=t_dates.to_period("M") + 1)
    sd_a = vol_a.reindex(days.to_period("M")).fillna(0.01).values
    pair = "MinVar vs EW"
    return {
        "gate_r": {pair: pd.DataFrame({"delta": delta})},
        "gate": {pair: pd.DataFrame({"delta": delta.where(delta.index > t_dates[36])})},
        "daily_net": {(pair, "Aggressive"): pd.Series(rng.normal(0, 1, len(days)) * sd_a, index=days),
                      (pair, "Robust"): pd.Series(rng.normal(0, 0.01, len(days)), index=days)},
    }


def test_recovers_a_planted_link():
    res = _fake_results(link=1.0)
    row = trust_validation(res).loc["MinVar vs EW"]
    assert abs(row["slope_gate_r"] - 2.0) < 0.3      # true slope 2·link
    assert row["t_nw_gate_r"] > 5 and row["spearman_gate_r"] > 0.5
    assert row["months"] == len(res["gate_r"]["MinVar vs EW"])   # every δ_t has a next month


def test_no_link_gives_no_signal():
    row = trust_validation(_fake_results(link=0.0, seed=1)).loc["MinVar vs EW"]
    assert abs(row["t_nw_gate_r"]) < 3 and abs(row["spearman_gate_r"]) < 0.3


def test_uses_only_past_delta():
    """δ_t is matched with the month after t: shifting δ by a month must change the answer."""
    res = _fake_results(link=1.0)
    shifted = res["gate_r"]["MinVar vs EW"]["delta"].shift(1).dropna()
    res["gate_r"]["MinVar vs EW"] = pd.DataFrame({"delta": shifted})
    assert abs(trust_validation(res).loc["MinVar vs EW", "spearman_gate_r"]) < 0.3
