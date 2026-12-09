"""Disagreement measures and the two gates.

δ is always the weight on the aggressive portfolio: w = δ·w_A + (1 − δ)·w_R.

Gate-R (main rule). With active bet d = w_A − w_R and metric matrix M (covariance):
    cross-disagreement  D² = d'Md                       (ex-ante tracking error²)
    self-disagreement   V  = E‖d_b − d̄‖²_M over bootstrap resamples of the window
    δ = max(0, 1 − V / D²)
E[D²] = signal + V, so δ estimates signal / (signal + noise): the Tu–Zhou optimum.

Gate-P (benchmark). δ = δ_max · (1 − p_t), p_t = percentile rank of D within its
own trailing history. It reacts to the volatility level, which Gate-R does not.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------- distances
def tracking_error(w_a, w_r, cov) -> float:
    """Ex-ante tracking error sqrt(d'Σd) between two portfolios (daily units)."""
    d = np.asarray(w_a, float) - np.asarray(w_r, float)
    return float(np.sqrt(max(d @ np.asarray(cov) @ d, 0.0)))


def euclidean_distance(w_a, w_r) -> float:
    return float(np.linalg.norm(np.asarray(w_a, float) - np.asarray(w_r, float)))


def cosine_dissimilarity(w_a, w_r) -> float:
    a, r = np.asarray(w_a, float), np.asarray(w_r, float)
    denom = np.linalg.norm(a) * np.linalg.norm(r)
    return float(1.0 - (a @ r) / denom) if denom > 0 else 0.0


DISTANCES = {
    "tracking_error": lambda a, r, cov: tracking_error(a, r, cov),
    "euclidean": lambda a, r, cov: euclidean_distance(a, r),
    "cosine": lambda a, r, cov: cosine_dissimilarity(a, r),
}


# ------------------------------------------------------------------------ Gate-P
def percentile_rank(history, current: float) -> float:
    """p = (1/H) Σ 1{D_{t−s} < D_t}: share of `history` strictly below `current` (§3.9)."""
    h = np.asarray(history, float)
    h = h[np.isfinite(h)]
    if h.size == 0:
        return 0.5
    return float(np.mean(h < current))


def compute_gate(d_history: list, d_current: float, delta_max: float) -> float:
    """Gate-P: δ = δ_max · (1 − p_t)."""
    return float(delta_max * (1.0 - percentile_rank(d_history, d_current)))


# ------------------------------------------------------------------------ Gate-R
def stationary_bootstrap_indices(T: int, mean_block: float, B: int, rng) -> np.ndarray:
    """B × T row indices from the stationary bootstrap (Politis & Romano 1994).

    Each row starts a new block with probability 1/mean_block, otherwise continues
    the previous block (wrapping around). Whole days are resampled, so cross-asset
    correlation is kept; blocks keep short-run volatility clustering.
    """
    idx = np.empty((B, T), dtype=int)
    idx[:, 0] = rng.integers(T, size=B)
    p_new = 1.0 / mean_block
    for t in range(1, T):
        new = rng.random(B) < p_new
        idx[:, t] = np.where(new, rng.integers(T, size=B), (idx[:, t - 1] + 1) % T)
    return idx


def bayesian_block_weights(T: int, block: int, B: int, rng) -> np.ndarray:
    """B × T observation weights of the block Bayesian bootstrap (Rubin 1981).

    Each contiguous block of `block` days (random phase) shares one Exp(1) weight, and
    each row is normalised to sum to 1. Unlike resampling with replacement, every day
    keeps a positive weight, so a resampled covariance never loses rank. With
    replacement only ~63% of days appear, so for N close to that number the resampled
    covariance is near-singular and unconstrained GMV weights explode.
    """
    k = -(-T // block) + 1                                 # blocks covering T days at any phase
    g = rng.exponential(1.0, (B, k))
    phase = rng.integers(block, size=B)
    pos = (np.arange(T)[None, :] + phase[:, None]) // block
    w = np.take_along_axis(g, pos, axis=1)
    return w / w.sum(axis=1, keepdims=True)


def weighted_pseudo_sample(R, w) -> np.ndarray:
    """T × N pseudo-returns whose sample mean is the weighted mean w'R and whose sample
    covariance equals the weighted covariance up to O(1/T), so rules that take a
    returns window (including Ledoit–Wolf fits) can be re-run on a weighted resample."""
    R = np.asarray(R, float)
    m = w @ R
    a = np.sqrt(w * (len(w) - 1) / (1.0 - w @ w))
    Y = a[:, None] * (R - m)
    return Y - Y.mean(axis=0) + m


def self_disagreement(d_boot, metric) -> float:
    """V = mean_b (d_b − d̄)' M (d_b − d̄) for bootstrap active bets d_boot (B × N)."""
    dev = np.asarray(d_boot, float)
    dev = dev - dev.mean(axis=0)
    return float(np.mean(np.einsum("bi,ij,bj->b", dev, np.asarray(metric, float), dev)))


def ratio_gate(d2: float, v: float) -> float:
    """Gate-R: δ = max(0, 1 − V/D²); δ = 0 when the portfolios coincide."""
    if not (np.isfinite(d2) and np.isfinite(v)) or d2 <= 0:
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - v / d2)))


def tu_zhou_plugin(d2: float, v: float) -> float:
    """Tu–Zhou δ* = π1/(π1 + π2) with plug-in π̂1 = D², π̂2 = V (no bias correction).

    Gate-R is the same formula with the unbiased π̂1 = D² − V, since E[D²] = S + V.
    """
    if not (np.isfinite(d2) and np.isfinite(v)) or d2 <= 0 or d2 + v <= 0:
        return 0.0
    return float(d2 / (d2 + v))


# ------------------------------------------------------- turnover-aware gates
def smooth_delta(delta, lam: float) -> np.ndarray:
    """EWMA of a δ series: δ̃_t = λ·δ̃_{t−1} + (1 − λ)·δ_t, started at the first finite δ.
    Uses only δ dated ≤ t. NaN inputs (e.g. Gate-P before it is defined) stay NaN."""
    d = np.asarray(delta, float)
    out = np.full_like(d, np.nan)
    prev = np.nan
    for i, x in enumerate(d):
        if np.isfinite(x):
            prev = x if not np.isfinite(prev) else lam * prev + (1 - lam) * x
            out[i] = prev
    return out


def band_delta(delta, band: float) -> np.ndarray:
    """No-trade band: hold the previous δ unless the new target moves by more than `band`."""
    d = np.asarray(delta, float)
    out = np.full_like(d, np.nan)
    held = np.nan
    for i, x in enumerate(d):
        if np.isfinite(x):
            if not np.isfinite(held) or abs(x - held) > band:
                held = x
            out[i] = held
    return out


# ------------------------------------------------------------------------ blend
def blend_weights(w_a, w_r, delta_t) -> np.ndarray:
    """δ on the aggressive portfolio, (1 − δ) on the robust one."""
    return delta_t * np.asarray(w_a, float) + (1.0 - delta_t) * np.asarray(w_r, float)
