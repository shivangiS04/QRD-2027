"""Block Bayesian bootstrap: weights, pseudo-samples, and the high-N/T remedy (synthetic)."""
import numpy as np
import pandas as pd
import pytest

import montecarlo as mc
from disagreement_gate import bayesian_block_weights, self_disagreement, weighted_pseudo_sample


def test_weights_are_positive_normalised_and_blocked():
    w = bayesian_block_weights(100, 10, 50, np.random.default_rng(0))
    assert w.shape == (50, 100) and (w > 0).all()
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    # each row is piecewise constant: at most ceil(100/10)+1 distinct values, in runs of <= 10
    for row in w[:5]:
        changes = np.flatnonzero(np.diff(row) != 0)
        assert len(changes) <= 10 and np.all(np.diff(changes) == 10)


def test_weights_have_bootstrap_variance():
    """T·w_i has variance ≈ 1 for block length 1, as for the multinomial bootstrap."""
    w = bayesian_block_weights(500, 1, 400, np.random.default_rng(1))
    assert np.var(500 * w) == pytest.approx(1.0, abs=0.05)


def test_pseudo_sample_matches_weighted_moments():
    rng = np.random.default_rng(2)
    R = rng.standard_normal((252, 8)) @ np.diag(np.linspace(0.01, 0.03, 8))
    w = bayesian_block_weights(252, 20, 1, rng)[0]
    X = weighted_pseudo_sample(R, w)
    m = w @ R
    C = ((R - m) * w[:, None]).T @ (R - m) / (1 - w @ w)
    np.testing.assert_allclose(X.mean(axis=0), m, atol=1e-15)
    rel_err = np.linalg.norm(np.cov(X, rowvar=False) - C) / np.linalg.norm(C)
    assert rel_err < 0.05                                  # O(1/T) recentring term only


def test_bayesian_bootstrap_does_not_explode_at_high_n_over_t():
    """Unconstrained GMV with N close to the ~63% of distinct days a resample keeps:
    the stationary bootstrap's V-hat explodes, the block Bayesian one stays near the truth."""
    rng = np.random.default_rng(3)
    T, N, B = 120, 60, 40
    S = 1e-4 * (np.full((N, N), 0.3) + np.diag(np.full(N, 0.7)))
    w_star = np.linalg.solve(S, np.ones(N)); w_star /= w_star.sum()
    v_true = (w_star @ S @ w_star) * (N - 1) / (T - N - 1)
    R = rng.standard_normal((T, N)) @ np.linalg.cholesky(S).T
    v = {m: self_disagreement(np.array([mc.active_bet(X) for X in mc.resamples(R, B, rng, m)]), S)
         for m in ("stationary", "bayesian")}
    assert v["stationary"] > 4 * v_true                    # 6.8x-8.8x across seeds
    assert 0.2 * v_true < v["bayesian"] < 2 * v_true


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        mc.resamples(np.zeros((10, 2)), 2, np.random.default_rng(0), "jackknife")
