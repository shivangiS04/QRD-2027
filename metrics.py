"""Performance metrics and statistical tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


def _arr(x) -> np.ndarray:
    a = np.asarray(x, float)
    return a[np.isfinite(a)]


def annualised_return(monthly_returns: pd.Series | np.ndarray) -> float:
    r = _arr(monthly_returns)
    return float(np.prod(1 + r) ** (12 / len(r)) - 1) if len(r) else np.nan


def annualised_vol(monthly_returns: pd.Series | np.ndarray) -> float:
    return float(np.std(_arr(monthly_returns), ddof=1) * np.sqrt(12))


def sharpe_ratio(monthly_returns: pd.Series | np.ndarray, rf_monthly: float = cfg.RF_MONTHLY) -> float:
    ex = _arr(monthly_returns) - rf_monthly
    sd = np.std(ex, ddof=1)
    return float(ex.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan


def max_drawdown(monthly_returns: pd.Series | np.ndarray) -> float:
    wealth = np.cumprod(1 + _arr(monthly_returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.min(wealth / peak - 1))


def calmar_ratio(monthly_returns: pd.Series | np.ndarray) -> float:
    mdd = max_drawdown(monthly_returns)
    return float(annualised_return(monthly_returns) / abs(mdd)) if mdd < 0 else np.nan


def avg_monthly_turnover(weights_history: pd.Series | pd.DataFrame) -> float:
    """Mean one-way turnover Σ|Δw|.

    Accepts either a Series of realised (drift-adjusted) turnover, or a DataFrame of
    target weights (rows = rebalance dates), in which case drift is ignored.
    """
    if isinstance(weights_history, pd.Series):
        return float(weights_history.iloc[1:].mean())
    W = pd.DataFrame(weights_history).fillna(0.0)
    return float(W.diff().abs().sum(axis=1).iloc[1:].mean())


def net_returns(monthly_returns: pd.Series | np.ndarray, turnover: pd.Series | np.ndarray,
                tc_roundtrip: float = cfg.TC_ROUNDTRIP) -> pd.Series:
    r = pd.Series(monthly_returns)
    to = pd.Series(turnover).reindex(r.index).fillna(0.0)
    return (1 + r) * (1 - to * tc_roundtrip / 2) - 1


def net_sharpe(monthly_returns: pd.Series | np.ndarray, turnover: pd.Series | np.ndarray,
               tc_roundtrip: float = cfg.TC_ROUNDTRIP,
               rf_monthly: float = cfg.RF_MONTHLY) -> float:
    """Sharpe ratio of gross returns after deducting turnover × TC_roundtrip / 2."""
    return sharpe_ratio(net_returns(monthly_returns, turnover, tc_roundtrip), rf_monthly)


# ---------------------------------------------------------------------------
# Ledoit & Wolf (2008) HAC test for equality of Sharpe ratios
# ---------------------------------------------------------------------------
def _qs_kernel(x: np.ndarray) -> np.ndarray:
    out = np.ones_like(x)
    nz = x != 0
    z = 6 * np.pi * x[nz] / 5
    out[nz] = 25 / (12 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def _hac_qs(y: np.ndarray) -> np.ndarray:
    """Quadratic-spectral HAC covariance with Andrews (1991) AR(1) plug-in bandwidth."""
    T, k = y.shape
    num = den = 0.0
    for j in range(k):
        x0, x1 = y[:-1, j], y[1:, j]
        rho = np.clip(np.dot(x0, x1) / np.dot(x0, x0), -0.97, 0.97)
        s2 = np.mean((x1 - rho * x0) ** 2)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    alpha2 = num / den if den > 0 else 0.0
    S_T = 1.3221 * (alpha2 * T) ** 0.2
    psi = y.T @ y / T
    if S_T > 0:
        lags = np.arange(1, T)
        kw = _qs_kernel(lags / S_T)
        for j, w in zip(lags, kw):
            G = y[j:].T @ y[:-j] / T
            psi += w * (G + G.T)
    return psi * T / (T - k)


def _sharpe_diff_parts(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """For excess returns x (T x 2): Sharpe difference, centred moment series y (T x 4)
    and the delta-method gradient (Ledoit & Wolf 2008, Section 2)."""
    mu = x.mean(0)
    gam = (x ** 2).mean(0)
    var = gam - mu ** 2
    diff = mu[0] / np.sqrt(var[0]) - mu[1] / np.sqrt(var[1])
    y = np.column_stack([x[:, 0] - mu[0], x[:, 1] - mu[1], x[:, 0] ** 2 - gam[0], x[:, 1] ** 2 - gam[1]])
    grad = np.array([
        gam[0] / var[0] ** 1.5, -gam[1] / var[1] ** 1.5,
        -mu[0] / (2 * var[0] ** 1.5), mu[1] / (2 * var[1] ** 1.5),
    ])
    return float(diff), y, grad


def _excess_pair(returns_a, returns_b, rf_monthly: float) -> np.ndarray:
    df = pd.concat([pd.Series(returns_a), pd.Series(returns_b)], axis=1).dropna()
    return df.values - rf_monthly


def ledoit_wolf_sharpe_test(returns_a: pd.Series | np.ndarray, returns_b: pd.Series | np.ndarray,
                            rf_monthly: float = cfg.RF_MONTHLY) -> tuple[float, float]:
    """H0: SR_a = SR_b. Returns (z statistic, two-sided p-value).

    Delta method on (μ_a, μ_b, E[r_a²], E[r_b²]) with a QS-kernel HAC estimate of
    the long-run covariance (Ledoit & Wolf 2008, Section 3.1).
    """
    x = _excess_pair(returns_a, returns_b, rf_monthly)
    T = len(x)
    diff, y, grad = _sharpe_diff_parts(x)
    psi = _hac_qs(y)
    se = np.sqrt(max(grad @ psi @ grad, 1e-300) / T)
    z = diff / se
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def circular_block_indices(T: int, block: int, M: int, rng) -> np.ndarray:
    """M x (l*block) row indices of the circular block bootstrap, l = T // block blocks."""
    n_blocks = T // block
    starts = rng.integers(0, T, size=(M, n_blocks))
    return ((starts[:, :, None] + np.arange(block)) % T).reshape(M, n_blocks * block)


def ledoit_wolf_bootstrap_sharpe_test(returns_a: pd.Series | np.ndarray, returns_b: pd.Series | np.ndarray,
                                      block: int = cfg.SR_BOOT_BLOCK, M: int = cfg.SR_BOOT_M,
                                      seed: int = cfg.SR_BOOT_SEED,
                                      rf_monthly: float = cfg.RF_MONTHLY) -> float:
    """H0: SR_a = SR_b. Two-sided p-value of the studentized circular block bootstrap
    (Ledoit & Wolf 2008, Section 3.2.2 and Remark 3.2).

    The original standard error uses the QS-kernel HAC estimate (not prewhitened);
    each resample uses the block-sum ("natural") standard error.
    """
    x = _excess_pair(returns_a, returns_b, rf_monthly)
    T = len(x)
    diff, y, grad = _sharpe_diff_parts(x)
    se = np.sqrt(max(grad @ _hac_qs(y) @ grad, 1e-300) / T)
    d = abs(diff) / se
    idx = circular_block_indices(T, block, M, np.random.default_rng(seed))
    n_blocks = idx.shape[1] // block
    d_star = np.empty(M)
    for m in range(M):
        diff_b, y_b, grad_b = _sharpe_diff_parts(x[idx[m]])
        psi_blocks = y_b.reshape(n_blocks, block, 4).sum(1) / np.sqrt(block)
        psi_b = psi_blocks.T @ psi_blocks / n_blocks
        se_b = np.sqrt(max(grad_b @ psi_b @ grad_b, 1e-300) / len(y_b))
        d_star[m] = abs(diff_b - diff) / se_b
    return float((np.sum(d_star >= d) + 1) / (M + 1))


def average_sharpe_diff_test(returns_a: pd.DataFrame, returns_b: pd.DataFrame,
                             block: int = cfg.SR_BOOT_BLOCK, M: int = cfg.SR_BOOT_M,
                             seed: int = cfg.SR_BOOT_SEED, level: float = cfg.CI_LEVEL) -> dict:
    """H0: the average over pairs (columns) of SR_a − SR_b is zero.

    Annualised Sharpe ratios. Months are resampled jointly across all pairs with the
    circular block bootstrap, so cross-pair dependence is kept. Basic bootstrap
    p-value and confidence interval for the average difference.
    """
    a, b = returns_a.values, returns_b.values
    stat = lambda i: float(np.mean([sharpe_ratio(a[i, k]) - sharpe_ratio(b[i, k])  # noqa: E731
                                    for k in range(a.shape[1])]))
    T = len(a)
    est = stat(np.arange(T))
    idx = circular_block_indices(T, block, M, np.random.default_rng(seed))
    boot = np.array([stat(idx[m]) for m in range(M)])
    q_lo, q_hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = (np.sum(np.abs(boot - est) >= abs(est)) + 1) / (M + 1)
    return {"Mean SR A": float(np.mean([sharpe_ratio(a[:, k]) for k in range(a.shape[1])])),
            "Mean SR B": float(np.mean([sharpe_ratio(b[:, k]) for k in range(b.shape[1])])),
            "Diff": est, "CI Low": float(2 * est - q_hi), "CI High": float(2 * est - q_lo),
            "p-value": float(p)}


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio (Bailey & López de Prado 2014)
# ---------------------------------------------------------------------------
def deflated_sharpe_ratio(sharpe: float, n_trials: int, T: int, skew: float, kurtosis: float,
                          sr_std_trials: float | None = None) -> float:
    """Probability that the true (per-period) Sharpe exceeds the expected maximum
    Sharpe of `n_trials` unskilled strategies.

    `sharpe` must be in the same (non-annualised) frequency as T. `kurtosis` is the
    raw (non-excess) kurtosis. `sr_std_trials` is the cross-sectional std of the
    trials' Sharpe ratios; if omitted, the null std 1/sqrt(T-1) is used.
    """
    gamma = 0.5772156649015329
    if sr_std_trials is None or not np.isfinite(sr_std_trials):
        sr_std_trials = 1.0 / np.sqrt(T - 1)
    if n_trials > 1:
        sr0 = sr_std_trials * ((1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
                               + gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    denom = np.sqrt(max(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2, 1e-12))
    return float(stats.norm.cdf((sharpe - sr0) * np.sqrt(T - 1) / denom))


def certainty_equivalent(monthly_returns: pd.Series | np.ndarray,
                         gamma: float = cfg.CER_GAMMA) -> float:
    """Annualised certainty-equivalent return: CER = mu - (gamma/2)*sigma^2."""
    mu = annualised_return(monthly_returns)
    sigma2 = annualised_vol(monthly_returns) ** 2
    return float(mu - 0.5 * gamma * sigma2)


def summary_metrics(net: pd.Series, gross: pd.Series, turnover: pd.Series) -> dict:
    return {
        "Ann. Return": annualised_return(gross),
        "Ann. Vol": annualised_vol(gross),
        "Sharpe": sharpe_ratio(gross),
        "Max DD": max_drawdown(gross),
        "Calmar": calmar_ratio(gross),
        "Avg Turnover": avg_monthly_turnover(turnover),
        "Net Ann. Return": annualised_return(net),
        "Net Sharpe": net_sharpe(gross, turnover),
        "Net CER": certainty_equivalent(net),
    }


# ---------------------------------------------------------------------------
# Multiple testing (family = all comparisons in one table)
# ---------------------------------------------------------------------------
def holm_adjust(p) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values; controls the family-wise error rate."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bh_adjust(p) -> np.ndarray:
    """Benjamini–Hochberg (1995) adjusted p-values; controls the false discovery rate."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.minimum.accumulate((m / np.arange(m, 0, -1) * p[order][::-1]))[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def average_drawdown_diff_test(returns_a: pd.DataFrame, returns_b: pd.DataFrame,
                               block: int = cfg.SR_BOOT_BLOCK, M: int = cfg.SR_BOOT_M,
                               seed: int = cfg.SR_BOOT_SEED, level: float = cfg.CI_LEVEL) -> dict:
    """H0: the average over pairs (columns) of MaxDD_a − MaxDD_b is zero.

    Same joint circular block bootstrap as `average_sharpe_diff_test`. Drawdowns are
    negative numbers, so a positive difference means A has the smaller drawdown.
    """
    a, b = returns_a.values, returns_b.values
    stat = lambda i: float(np.mean([max_drawdown(a[i, k]) - max_drawdown(b[i, k])  # noqa: E731
                                    for k in range(a.shape[1])]))
    T = len(a)
    est = stat(np.arange(T))
    idx = circular_block_indices(T, block, M, np.random.default_rng(seed))
    boot = np.array([stat(idx[m]) for m in range(M)])
    q_lo, q_hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    # Drawdowns have a skewed bootstrap distribution, so the p-value inverts the same
    # basic interval as the CI (0 lies outside the 1−α basic CI iff p < α).
    p = min(1.0, 2 * (min(np.sum(boot >= 2 * est), np.sum(boot <= 2 * est)) + 1) / (M + 1))
    return {"Mean MaxDD A": float(np.mean([max_drawdown(a[:, k]) for k in range(a.shape[1])])),
            "Mean MaxDD B": float(np.mean([max_drawdown(b[:, k]) for k in range(b.shape[1])])),
            "Diff": est, "CI Low": float(2 * est - q_hi), "CI High": float(2 * est - q_lo),
            "p-value": float(p)}


# ---------------------------------------------------------------------------
# Out-of-sample variance (the loss Gate-R targets is a variance loss)
# ---------------------------------------------------------------------------
def ledoit_wolf_variance_test(returns_a: pd.Series | np.ndarray,
                              returns_b: pd.Series | np.ndarray) -> tuple[float, float, float]:
    """H0: Var_a = Var_b. Returns (log variance ratio log σ²_a − log σ²_b, z, two-sided p).

    Ledoit & Wolf (2011): delta method on (μ_a, μ_b, E[r_a²], E[r_b²]) with the same
    QS-kernel HAC covariance as the Sharpe test. Variances are estimated far more
    precisely than means, so this test has much more power than the Sharpe test.
    """
    x = _excess_pair(returns_a, returns_b, 0.0)
    T = len(x)
    _, y, _ = _sharpe_diff_parts(x)          # same centred moment series
    mu, gam = x.mean(0), (x ** 2).mean(0)
    var = gam - mu ** 2
    diff = float(np.log(var[0]) - np.log(var[1]))
    grad = np.array([-2 * mu[0] / var[0], 2 * mu[1] / var[1], 1 / var[0], -1 / var[1]])
    se = np.sqrt(max(grad @ _hac_qs(y) @ grad, 1e-300) / T)
    z = diff / se
    return diff, float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def average_vol_diff_test(returns_a: pd.DataFrame, returns_b: pd.DataFrame,
                          block: int = cfg.SR_BOOT_BLOCK, M: int = cfg.SR_BOOT_M,
                          seed: int = cfg.SR_BOOT_SEED, level: float = cfg.CI_LEVEL) -> dict:
    """H0: the average over pairs (columns) of AnnVol_a − AnnVol_b is zero.

    Same joint circular block bootstrap as `average_sharpe_diff_test` (months resampled
    jointly across pairs); basic bootstrap CI and p-value.
    """
    a, b = returns_a.values, returns_b.values
    stat = lambda i: float(np.mean([annualised_vol(a[i, k]) - annualised_vol(b[i, k])  # noqa: E731
                                    for k in range(a.shape[1])]))
    T = len(a)
    est = stat(np.arange(T))
    idx = circular_block_indices(T, block, M, np.random.default_rng(seed))
    boot = np.array([stat(idx[m]) for m in range(M)])
    q_lo, q_hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = (np.sum(np.abs(boot - est) >= abs(est)) + 1) / (M + 1)
    return {"Mean Vol A": float(np.mean([annualised_vol(a[:, k]) for k in range(a.shape[1])])),
            "Mean Vol B": float(np.mean([annualised_vol(b[:, k]) for k in range(b.shape[1])])),
            "Diff": est, "CI Low": float(2 * est - q_hi), "CI High": float(2 * est - q_lo),
            "p-value": float(p)}
