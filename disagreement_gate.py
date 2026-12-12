"""Disagreement measures and the two gates.

δ is always the weight on the aggressive portfolio: w = δ·w_A + (1 − δ)·w_R.

Gate-R (main rule). With active bet d = w_A − w_R and metric matrix M (covariance):
    cross-disagreement  D² = d'Md                       (ex-ante tracking error²)
    self-disagreement   V  = E‖d_b − d̄‖²_M over bootstrap resamples of the window
    δ = max(0, 1 − V / D²)
E[D²] = signal + V, so δ estimates signal / (signal + noise): the Tu–Zhou optimum.

Gate-P (benchmark). δ = δ_max · (1 − p_t), p_t = percentile rank of D within its
own trailing history. It reacts to the volatility level, which Gate-R does not.

Gate-S (extension). Gate-R applied block by block across the spectrum of M, so each
group of directions of the active bet gets its own δ_g = max(0, 1 − V_g / D²_g).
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


# ------------------------------------------------------------------------ Gate-S
def dyadic_blocks(n: int) -> list[slice]:
    """Consecutive blocks of sizes 1, 2, 4, ... covering 0..n−1; the last takes what is left."""
    out, start, size = [], 0, 1
    while start < n:
        out.append(slice(start, min(n, start + size)))
        start, size = start + size, 2 * size
    return out


def spectral_gate(d, d_boot, metric, blocks=dyadic_blocks) -> tuple[np.ndarray, np.ndarray]:
    """Gate-S: Gate-R applied block by block across the spectrum of M.

    u_1, ..., u_{N−1} are the eigenvectors of M restricted to zero-sum bets, by decreasing
    eigenvalue λ_k (u_1 is the market-like direction). They are orthogonal in both the
    Euclidean and the M inner product, so with a_k = u_k'd
        D² = Σ_k λ_k a_k²,    V = Σ_k λ_k Var_b(u_k'd_b),
    and Proposition 1 holds direction by direction. Within each block g of directions
        δ_g = max(0, 1 − V_g / D²_g),    d̃ = Σ_g δ_g P_g d,
    with P_g the projector on the block. One block covering every direction is Gate-R.
    The oracle risk Σ_g S_g V_g / (S_g + V_g) is never above Gate-R's S V / (S + V) and is
    equal only when S_g / V_g is the same in every block.

    Returns (d̃, table): d̃ sums to zero; table has one row (D²_g, V_g, δ_g) per block.
    w_R + d̃ can have negative entries; project it on the simplex in the M norm.
    """
    d, M = np.asarray(d, float), np.asarray(metric, float)
    n = len(d)
    C = np.eye(n) - 1.0 / n
    lam, U = np.linalg.eigh(C @ M @ C)
    keep = np.argsort(lam)[::-1][: n - 1]            # drop the null direction (1, ..., 1)
    lam, U = lam[keep], U[:, keep]
    a = U.T @ d
    dev = np.asarray(d_boot, float)
    dev = dev - dev.mean(axis=0)
    d2_k = lam * a ** 2
    v_k = lam * np.mean((dev @ U) ** 2, axis=0)
    delta_k = np.empty(n - 1)
    table = []
    for b in blocks(n - 1):
        d2_g, v_g = float(d2_k[b].sum()), float(v_k[b].sum())
        delta_k[b] = ratio_gate(d2_g, v_g)
        table.append((d2_g, v_g, delta_k[b.start]))
    return U @ (delta_k * a), np.array(table)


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
