"""Portfolio construction rules.

Every strategy has the signature ``fn(returns, cov_matrix) -> np.ndarray`` where
``returns`` is the trailing window of daily returns (T x N DataFrame) and
``cov_matrix`` is the sample covariance of that window (N x N, daily units); the
Ledoit-Wolf estimate is used only as the metric M of the gate. All outputs are
long-only and fully invested. If an optimiser fails, the strategy falls back to
1/N and logs a warning.

Note on min_variance vs ledoit_wolf_minvar: ``min_variance`` recomputes the
*sample* covariance of ``returns`` (the textbook GMV), so it does not depend on
what the caller passes, while ``ledoit_wolf_minvar`` uses sklearn's LedoitWolf
estimate.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

import config as cfg

log = logging.getLogger(__name__)
FALLBACK_COUNTS: dict[str, int] = {}


def _ew(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _fallback(name: str, n: int, reason: str) -> np.ndarray:
    FALLBACK_COUNTS[name] = FALLBACK_COUNTS.get(name, 0) + 1
    log.warning("%s: optimiser failed (%s); falling back to equal weight", name, reason)
    return _ew(n)


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    w[w < 1e-8] = 0.0
    return w / w.sum()


def _valid(w) -> bool:
    return w is not None and np.all(np.isfinite(w)) and w.sum() > 0


def _min_var_weights(cov: np.ndarray, name: str) -> np.ndarray:
    n = cov.shape[0]
    scale = np.mean(np.diag(cov))
    S = cov / scale                      # conditioning
    x0 = _ew(n)
    res = minimize(
        lambda w: w @ S @ w, x0, jac=lambda w: 2 * S @ w, method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success or not _valid(res.x):
        return _fallback(name, n, res.message)
    return _clean(res.x)


def project_long_only(w: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """Nearest long-only, fully invested portfolio to w in the metric norm:
    argmin (x − w)'M(x − w) over the simplex. The simplex is convex, so the result is
    never further (in the M norm) from any long-only target than w is. Used by Gate-S.
    If the solver fails, negative weights are clipped and the rest rescaled (closer to w
    than 1/N would be), and the failure is logged and counted."""
    w = np.asarray(w, float)
    n = len(w)
    if w.min() >= 0:
        return _clean(w)
    S = metric / np.mean(np.diag(metric))    # conditioning
    x0 = _clean(w)
    res = minimize(
        lambda x: (x - w) @ S @ (x - w), x0, jac=lambda x: 2 * S @ (x - w), method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n)}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success or not _valid(res.x):
        FALLBACK_COUNTS["project_long_only"] = FALLBACK_COUNTS.get("project_long_only", 0) + 1
        log.warning("project_long_only: optimiser failed (%s); clipping negative weights", res.message)
        return x0
    return _clean(res.x)


# ---------------------------------------------------------------------------
# Aggressive (optimised) strategies
# ---------------------------------------------------------------------------
def min_variance(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """Global minimum variance, long-only, on the sample covariance."""
    sample_cov = np.cov(np.asarray(returns, dtype=float), rowvar=False)
    return _min_var_weights(sample_cov, "min_variance")


def max_sharpe(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """Long-only tangency portfolio using sample mean returns.

    Solved via the convex reformulation  min y'Σy  s.t. (μ - r_f)'y = 1, y >= 0,
    w = y / Σy  (Cornuejols & Tütüncü). Annualised inputs for conditioning.
    """
    n = cov_matrix.shape[0]
    mu_ex = np.asarray(returns.mean(), dtype=float) * 252 - cfg.RF_ANNUAL
    if not np.any(mu_ex > 0):
        return _fallback("max_sharpe", n, "no asset with positive excess mean")
    S = cov_matrix * 252
    y0 = np.where(mu_ex > 0, mu_ex, 0.0)
    y0 = y0 / (mu_ex @ y0)
    res = minimize(
        lambda y: y @ S @ y, y0, jac=lambda y: 2 * S @ y, method="SLSQP",
        bounds=[(0.0, None)] * n,
        constraints=[{"type": "eq", "fun": lambda y: mu_ex @ y - 1.0, "jac": lambda y: mu_ex}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success or not _valid(res.x):
        return _fallback("max_sharpe", n, res.message)
    return _clean(res.x)


def inverse_vol(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """w_i ∝ 1/σ_i."""
    iv = 1.0 / np.sqrt(np.diag(cov_matrix))
    return iv / iv.sum()


def ledoit_wolf_minvar(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """Global minimum variance on sklearn's Ledoit-Wolf covariance."""
    lw_cov = LedoitWolf().fit(np.asarray(returns, dtype=float)).covariance_
    return _min_var_weights(lw_cov, "ledoit_wolf_minvar")


# ---------------------------------------------------------------------------
# HRP (López de Prado 2016), implemented from scratch
# ---------------------------------------------------------------------------
def _single_linkage(dist: np.ndarray) -> np.ndarray:
    """Agglomerative single-linkage clustering.

    Returns a scipy-style linkage matrix Z ((n-1) x 4): [id_a, id_b, distance, size].
    """
    n = dist.shape[0]
    D = dist.astype(float).copy()
    np.fill_diagonal(D, np.inf)
    active = list(range(n))           # positions in D
    ids = list(range(n))              # cluster id for each position
    sizes = [1] * n
    Z = np.zeros((n - 1, 4))
    for k in range(n - 1):
        sub = D[np.ix_(active, active)]
        i, j = np.unravel_index(np.argmin(sub), sub.shape)
        pi, pj = active[i], active[j]
        a, b = sorted((ids[pi], ids[pj]))
        Z[k] = [a, b, sub[i, j], sizes[pi] + sizes[pj]]
        # merge pj into pi: single linkage => element-wise minimum
        D[pi, :] = np.minimum(D[pi, :], D[pj, :])
        D[:, pi] = D[pi, :]
        D[pi, pi] = np.inf
        ids[pi] = n + k
        sizes[pi] = sizes[pi] + sizes[pj]
        active.remove(pj)
    return Z


def _quasi_diag(Z: np.ndarray) -> list[int]:
    """Order leaves so that similar assets sit next to each other."""
    n = Z.shape[0] + 1

    def expand(node: int) -> list[int]:
        if node < n:
            return [node]
        a, b = Z[node - n, :2].astype(int)
        return expand(a) + expand(b)

    return expand(2 * n - 2)


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    c = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(c)
    ivp /= ivp.sum()
    return float(ivp @ c @ ivp)


def _recursive_bisection(cov: np.ndarray, order: list[int]) -> np.ndarray:
    w = np.ones(cov.shape[0])
    clusters = [order]
    while clusters:
        clusters = [c[s:e] for c in clusters
                    for s, e in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            left, right = clusters[i], clusters[i + 1]
            v_l, v_r = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - v_l / (v_l + v_r)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
    return w / w.sum()


def hrp(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity: correlation distance -> single linkage ->
    quasi-diagonalisation -> recursive bisection with inverse-variance splits."""
    n = cov_matrix.shape[0]
    if n == 1:
        return np.ones(1)
    std = np.sqrt(np.diag(cov_matrix))
    corr = np.clip(cov_matrix / np.outer(std, std), -1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    order = _quasi_diag(_single_linkage(dist))
    w = _recursive_bisection(cov_matrix, order)
    if not _valid(w):
        return _fallback("hrp", n, "non-finite weights")
    return w


# ---------------------------------------------------------------------------
# Naive ("robust") benchmarks
# ---------------------------------------------------------------------------
def equal_weight(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    return _ew(cov_matrix.shape[0])


def erc(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution.

    Minimises Σ_i (RC_i/σ_p² − 1/N)², where RC_i = w_i (Σw)_i. This equals (up to
    a constant) the sum of squared pairwise differences in risk contributions,
    written in scale-free (percentage) form for numerical stability.
    """
    n = cov_matrix.shape[0]
    S = cov_matrix / np.mean(np.diag(cov_matrix))
    target = 1.0 / n

    def obj(w):
        mrc = S @ w
        var = w @ mrc
        return np.sum((w * mrc / var - target) ** 2) * 1e4

    # Starting point: convex log-barrier formulation (Spinu 2013),
    # min ½y'Sy − (1/N)Σlog y, whose normalised solution is the ERC portfolio.
    seed = minimize(
        lambda y: 0.5 * y @ S @ y - target * np.sum(np.log(y)),
        np.full(n, 1.0 / np.sqrt(n)), jac=lambda y: S @ y - target / y,
        method="L-BFGS-B", bounds=[(1e-10, None)] * n,
    )
    x0 = seed.x / seed.x.sum() if _valid(seed.x) else inverse_vol(returns, cov_matrix)
    if obj(x0) < 1e-8:
        return _clean(x0)
    res = minimize(
        obj, x0, method="SLSQP", bounds=[(1e-6, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"maxiter": 2000, "ftol": 1e-14},
    )
    if not _valid(res.x) or (not res.success and obj(res.x) > 1e-2):
        return _fallback("erc", n, res.message)
    return _clean(res.x)


AGGRESSIVE = [min_variance, max_sharpe, hrp, inverse_vol, ledoit_wolf_minvar]
ROBUST = [equal_weight, erc]
