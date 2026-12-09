"""Math invariants of the disagreement gates (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import LedoitWolf

import strategies as strat
from disagreement_gate import (percentile_rank, ratio_gate, self_disagreement,
                               stationary_bootstrap_indices, tracking_error)


def _factor_cov(n, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, n)
    return 1e-4 * np.outer(beta, beta) + np.diag(rng.uniform(1e-4, 6e-4, n))


def _gmv(S):
    w = np.linalg.solve(S, np.ones(len(S)))
    return w / w.sum()


def test_ratio_gate_bounds():
    assert ratio_gate(1.0, 0.25) == pytest.approx(0.75)
    assert ratio_gate(1.0, 2.0) == 0.0          # noise exceeds disagreement
    assert ratio_gate(0.0, 0.1) == 0.0          # identical portfolios
    assert ratio_gate(np.nan, 0.1) == 0.0


def test_percentile_rank_strict():
    assert percentile_rank([1, 2, 3, 4], 2.5) == 0.5
    assert percentile_rank([1, 2, 2, 3], 2) == 0.25   # ties do not count (paper §3.9)
    assert percentile_rank([], 1.0) == 0.5


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(1)
    idx = stationary_bootstrap_indices(252, 20, 50, rng)
    assert idx.shape == (50, 252)
    assert idx.min() >= 0 and idx.max() < 252
    continued = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % 252)
    assert 0.9 < continued < 0.99                 # ≈ 1 - 1/20


def test_gmv_disagreement_equals_excess_variance():
    """Proposition 3(a): ‖w_GMV − w_R‖²_Σ = σ²_R − σ²_GMV for any fully invested w_R."""
    S = _factor_cov(20)
    w = _gmv(S)
    w_r = np.random.default_rng(2).dirichlet(np.ones(20))
    assert tracking_error(w, w_r, S) ** 2 == pytest.approx(w_r @ S @ w_r - w @ S @ w, rel=1e-10)


def test_disagreement_decomposition():
    """Proposition 1: E[D²] = signal + noise (Monte Carlo, unconstrained GMV vs 1/N)."""
    n, T, reps = 15, 120, 1500
    S = _factor_cov(n, seed=3)
    L = np.linalg.cholesky(S)
    w_star, w_r = _gmv(S), np.full(n, 1 / n)
    rng = np.random.default_rng(4)
    W = np.array([_gmv(np.cov(rng.standard_normal((T, n)) @ L.T, rowvar=False)) for _ in range(reps)])
    d = W - w_r
    d2 = np.einsum("bi,ij,bj->b", d, S, d).mean()
    signal = (W.mean(0) - w_r) @ S @ (W.mean(0) - w_r)
    noise = self_disagreement(d, S)
    assert d2 == pytest.approx(signal + noise, rel=1e-8)          # exact in-sample identity
    closed_form = (w_star @ S @ w_star) * (n - 1) / (T - n - 1)    # Kempf–Memmel noise
    assert noise == pytest.approx(closed_form, rel=0.15)


@pytest.mark.parametrize("fn", [strat.min_variance, strat.inverse_vol, strat.hrp,
                                strat.erc, strat.ledoit_wolf_minvar])
def test_scale_invariance(fn):
    """Proposition 4: scaling returns leaves weights unchanged (max_sharpe excluded: fixed r_f)."""
    rng = np.random.default_rng(5)
    R = pd.DataFrame(rng.standard_normal((252, 12)) @ np.linalg.cholesky(_factor_cov(12)).T)
    w1 = fn(R, LedoitWolf().fit(R.values).covariance_)
    R2 = 3.0 * R
    w2 = fn(R2, LedoitWolf().fit(R2.values).covariance_)
    np.testing.assert_allclose(w1, w2, atol=1e-5)


def test_ratio_gate_scale_invariant():
    """D² and V both scale by s², so δ does not move with the volatility level."""
    S = _factor_cov(10)
    rng = np.random.default_rng(6)
    d, d_boot = rng.normal(0, 0.05, 10), rng.normal(0, 0.03, (40, 10))
    delta = ratio_gate(d @ S @ d, self_disagreement(d_boot, S))
    delta_scaled = ratio_gate(d @ (9 * S) @ d, self_disagreement(d_boot, 9 * S))
    assert delta == pytest.approx(delta_scaled)


def test_gate_p_needs_full_history():
    """Gate-P is undefined until H past D values exist (paper §5.2), then δ ∈ [0, δ_max]."""
    from backtest import Backtest
    sig = pd.Series(np.random.default_rng(7).random(50))
    g = Backtest.gate_from_signal(sig, delta_max=0.6, lookback=36)
    assert g["delta"].iloc[:36].isna().all()
    assert g["delta"].iloc[36:].between(0, 0.6).all()


def test_tu_zhou_plugin_is_uncorrected_ratio_gate():
    """Tu–Zhou plug-in δ = D²/(D²+V); Gate-R replaces π̂1 = D² by the unbiased D² − V."""
    from disagreement_gate import tu_zhou_plugin
    assert tu_zhou_plugin(1.0, 0.25) == pytest.approx(0.8)
    assert tu_zhou_plugin(0.0, 0.1) == 0.0
    assert tu_zhou_plugin(np.nan, 0.1) == 0.0
    for d2, v in [(1.0, 0.1), (1.0, 0.9), (0.5, 2.0)]:
        assert tu_zhou_plugin(d2, v) >= ratio_gate(d2, v)   # plug-in always trusts the optimiser more


def test_bps_alpha_is_consistent():
    """Proposition 3(c): the BPS estimator recovers the population intensity
    (1−c)R_b / (c + (1−c)R_b), R_b = (σ²_R − σ²_GMV)/σ²_GMV, when N and T are large."""
    from robustness import bps_alpha
    n, T = 100, 500
    S = _factor_cov(n, seed=8)
    w_star, b = _gmv(S), np.full(n, 1 / n)
    r_b = (b @ S @ b - w_star @ S @ w_star) / (w_star @ S @ w_star)
    c = n / T
    target = (1 - c) * r_b / (c + (1 - c) * r_b)
    rng = np.random.default_rng(9)
    L = np.linalg.cholesky(S)
    est = np.mean([bps_alpha(rng.standard_normal((T, n)) @ L.T) for _ in range(20)])
    assert est == pytest.approx(target, abs=0.02)
