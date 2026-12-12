"""Robustness checks for the disagreement gate."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config as cfg
from backtest import Backtest
from data_loader import compute_returns
from disagreement_gate import (band_delta, percentile_rank, ratio_gate, self_disagreement,
                               smooth_delta, spectral_gate, stationary_bootstrap_indices)
from metrics import (annualised_vol, avg_monthly_turnover, ledoit_wolf_bootstrap_sharpe_test,
                     ledoit_wolf_variance_test, max_drawdown, net_returns, sharpe_ratio)
from strategies import project_long_only

log = logging.getLogger(__name__)


def _ols(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with intercept; returns params, t-stats (classical SEs), R² and adj. R²."""
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    e = y - Xc @ beta
    n, k = Xc.shape
    s2 = e @ e / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xc.T @ Xc)))
    tss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - (e @ e) / tss
    return {"params": beta, "t": beta / se, "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k), "n": n}


def run_sensitivity_delta_max(backtest: Backtest, grid: list[float] = cfg.DELTA_MAX_GRID) -> pd.DataFrame:
    """Gate-P: net Sharpe for each pair × δ_max."""
    out = {}
    for pair, _, _ in backtest.pairs:
        out[pair] = {dm: sharpe_ratio(backtest.run_gated(pair, delta_max=dm)["net"]) for dm in grid}
    df = pd.DataFrame(out).T
    df.columns = [f"delta_max={c}" for c in df.columns]
    return df


def run_sensitivity_lookback(backtest: Backtest, grid: list[int] = cfg.LOOKBACK_GRID) -> pd.DataFrame:
    """Gate-P: net Sharpe for each pair × lookback H (months).

    Every H is scored on the same months: those where the longest H is defined. Otherwise
    shorter H would also include earlier (e.g. 2008) months and the comparison would mix
    the effect of H with the effect of the sample period.
    """
    out = {}
    for pair, _, _ in backtest.pairs:
        nets = {h: backtest.run_gated(pair, lookback=h)["net"] for h in grid}
        start = max(n.index[0] for n in nets.values())
        out[pair] = {h: sharpe_ratio(n.loc[start:]) for h, n in nets.items()}
    df = pd.DataFrame(out).T
    df.columns = [f"H={c}" for c in df.columns]
    return df


def run_alternative_distances(backtest: Backtest) -> pd.DataFrame:
    """Net Sharpe and mean δ of the gated strategy under each distance; plus rank
    correlation of each distance's D_t with the tracking-error D_t."""
    rows = []
    for pair, a, r in backtest.pairs:
        base = backtest.disagreement_series(a.__name__, r.__name__, "tracking_error")
        row = {"pair": pair}
        for dist in ("tracking_error", "euclidean", "cosine"):
            res = backtest.run_gated(pair, distance=dist)
            row[f"{dist}_net_sharpe"] = sharpe_ratio(res["net"])
            row[f"{dist}_mean_delta"] = float(res["delta"].mean())
            if dist != "tracking_error":
                d = backtest.disagreement_series(a.__name__, r.__name__, dist)
                row[f"{dist}_spearman_vs_te"] = float(base.corr(d, method="spearman"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("pair")


def volatility_proxies(backtest: Backtest, index_prices: pd.Series | None,
                       india_vix: pd.Series | None = None) -> pd.DataFrame:
    """Month-end realised vol (63d) and VIX proxy (21d rolling std), annualised,
    plus India VIX in decimal units (NaN before Mar-2008 or if unavailable).

    Uses Nifty 50 index returns; dates before the index history begins are filled
    with the equal-weighted universe return as a proxy.
    """
    ew = backtest.returns.mean(axis=1)
    if index_prices is not None and len(index_prices) > 0:
        idx_ret = compute_returns(index_prices.to_frame()).iloc[:, 0]
        mkt = idx_ret.reindex(ew.index).combine_first(ew)
        mkt.loc[: idx_ret.index.min()] = ew.loc[: idx_ret.index.min()]
    else:
        log.warning("No index data; using equal-weighted universe as market proxy.")
        mkt = ew
    vix = mkt.rolling(21).std() * np.sqrt(252)
    rv = mkt.rolling(63).std() * np.sqrt(252)
    daily = pd.DataFrame({"mkt_ret": mkt, "vix_proxy": vix, "realised_vol": rv})
    if india_vix is not None and len(india_vix) > 0:
        # Last close on or before each date, at most 5 trading days stale; no look-ahead.
        daily["india_vix"] = (india_vix / 100.0).reindex(daily.index, method="ffill", limit=5)
    else:
        daily["india_vix"] = np.nan
    return daily


def _orthogonal_gate(D: pd.Series, X: pd.DataFrame, delta_max: float, lookback: int) -> pd.Series:
    """At each t, regress D on vol over the trailing window [t-H, t] (no look-ahead),
    take the residual at t and rank it against the window's earlier residuals."""
    deltas = {}
    Dv, Xv = D.values, np.column_stack([np.ones(len(X)), X.values])
    for i, t in enumerate(D.index):
        lo = max(0, i - lookback)
        y, x = Dv[lo: i + 1], Xv[lo: i + 1]
        ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        if ok.sum() < max(lookback, x.shape[1] + 2) or not ok[-1]:   # same H-month rule as Gate-P
            deltas[t] = np.nan
            continue
        beta, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
        e = y[ok] - x[ok] @ beta
        deltas[t] = delta_max * (1 - percentile_rank(e[:-1], e[-1]))
    return pd.Series(deltas)


def run_volatility_proxy_test(backtest: Backtest, prices: pd.DataFrame | None = None, index_prices: pd.Series | None = None,
                              india_vix: pd.Series | None = None) -> dict:
    """Is the gate just volatility in disguise?

    Regresses D_t and each gate's delta on realised vol and India VIX (main specification;
    sample starts Mar-2008, when India VIX begins). Theory says Gate-P loads on the
    volatility level and Gate-R (scale-free) does not. A robustness specification replaces
    India VIX by the 21-day VIX proxy (columns suffixed _proxy).
    """
    vol = volatility_proxies(backtest, index_prices, india_vix)
    vol_m = vol.reindex(backtest.rebal_dates)[["realised_vol", "vix_proxy", "india_vix"]]
    X_cols = ["realised_vol", "india_vix"]        # main specification
    X_proxy = ["realised_vol", "vix_proxy"]       # robustness: volatility proxy
    r2_rows, perf_rows = [], []
    for pair, a, r in backtest.pairs:
        D = backtest.disagreement_series(a.__name__, r.__name__, "tracking_error")
        gated = backtest.run_gated(pair)
        gate_r = backtest.run_gate_r(pair)
        signals = {"D": D, "delta_gate_p": gated["delta"], "delta_gate_r": gate_r["delta"]}
        row = {"pair": pair}
        for name, y in signals.items():
            both = pd.concat([y.rename("y"), vol_m], axis=1).loc[cfg.OOS_START:]
            df = both[["y"] + X_cols].dropna()
            ols = _ols(df["y"].values, df[X_cols].values)
            row[f"R2_{name}"] = ols["r2"]
            if name == "D":
                row.update({"beta_realised_vol": ols["params"][1], "t_realised_vol": ols["t"][1],
                            "beta_india_vix": ols["params"][2], "t_india_vix": ols["t"][2], "n_obs": ols["n"]})
            dfp = both[["y"] + X_proxy].dropna()
            if len(dfp) > len(X_proxy) + 2:
                op = _ols(dfp["y"].values, dfp[X_proxy].values)
                row[f"R2_{name}_proxy"] = op["r2"]
                if name == "D":
                    row.update({"beta_vix_proxy": op["params"][2], "t_vix_proxy": op["t"][2],
                                "n_obs_proxy": op["n"]})
        r2_rows.append(row)

        vol_gate = backtest.gate_from_signal(vol_m["vix_proxy"], backtest.delta_max, backtest.lookback)
        vol_res = backtest.run_gated(pair, delta_series=vol_gate["delta"])
        orth_delta = _orthogonal_gate(D, vol_m.reindex(D.index), backtest.delta_max, backtest.lookback)
        orth_res = backtest.run_gated(pair, delta_series=orth_delta)
        # Comparisons involving history-based gates use their common period (§5.2).
        common = gated["net"].index.intersection(vol_res["net"].index).intersection(orth_res["net"].index)
        sr = lambda r: sharpe_ratio(r["net"].reindex(common))  # noqa: E731
        perf_rows.append({
            "pair": pair,
            "months": len(common),
            "gate_r_net_sharpe": sr(gate_r),
            "gate_p_net_sharpe": sr(gated),
            "volatility_gate_net_sharpe": sr(vol_res),
            "orthogonalised_gate_p_net_sharpe": sr(orth_res),
            "corr_delta_gate_p_vs_vol_gate": float(gated["delta"].corr(vol_res["delta"])),
            "corr_delta_gate_r_vs_vol_gate": float(gate_r["delta"].corr(vol_res["delta"])),
        })
    return {
        "r2": pd.DataFrame(r2_rows).set_index("pair"),
        "performance": pd.DataFrame(perf_rows).set_index("pair"),
        "vol_daily": vol,
    }


def cost_sensitivity(res: dict, cost_grid: tuple[float, ...] = cfg.COST_GRID) -> pd.DataFrame:
    """Net Sharpe of every (pair, variant) under alternative round-trip cost assumptions,
    recomputed from the already-simulated gross returns and turnover (no re-run of the
    backtest), on the common period where every variant exists (as Table 1b)."""
    start = max(s.index[0] for s in res["gross"].values())
    rows = []
    for (pair, variant), gross in res["gross"].items():
        gross = gross.loc[start:]
        turnover = res["turnover"][(pair, variant)].loc[start:]
        row = {"Pair": pair, "Variant": variant}
        for tc in cost_grid:
            nr = net_returns(gross, turnover, tc_roundtrip=tc)
            row[f"Net Sharpe (TC={tc:.3%})"] = sharpe_ratio(nr)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Extensions (run_extensions.py): turnover-aware gate, κ-scaled V, fuller costs, time-varying rf.
# All are scored on the common period `start` used by the paper's main tables.
# ---------------------------------------------------------------------------
def run_turnover_aware(backtest: Backtest, start, ewma_grid=cfg.DELTA_EWMA_GRID,
                       band_grid=cfg.DELTA_BAND_GRID) -> pd.DataFrame:
    """Gate-R with a smoothed δ (EWMA) or a no-trade band, against plain Gate-R and the
    hindsight Matched constant: net Sharpe, mean one-way turnover and mean δ per pair."""
    rows = []
    for pair, a, r in backtest.pairs:
        base = backtest.ratio_gate_series(a.__name__, r.__name__)["delta"].astype(float)
        rules = {"Gate-R": base, "Matched (hindsight)": pd.Series(base.mean(), index=base.index)}
        rules.update({f"EWMA lambda={lam}": pd.Series(smooth_delta(base, lam), index=base.index)
                      for lam in ewma_grid})
        rules.update({f"Band {b}": pd.Series(band_delta(base, b), index=base.index) for b in band_grid})
        for name, delta in rules.items():
            res = backtest.run_gated(pair, delta_series=delta)
            rows.append({"pair": pair, "rule": name,
                         "net_sharpe": sharpe_ratio(res["net"].loc[start:]),
                         "avg_turnover": avg_monthly_turnover(res["turnover"].loc[start:]),
                         "mean_delta": float(delta.mean())})
    return pd.DataFrame(rows)


def run_v_scale(backtest: Backtest, start, grid=cfg.V_SCALE_GRID) -> pd.DataFrame:
    """Gate-R with V multiplied by κ (κ > 1 offsets the downward bias of the bootstrap V)."""
    rows = []
    for pair, a, r in backtest.pairs:
        g = backtest.ratio_gate_series(a.__name__, r.__name__).astype(float)
        for kappa in grid:
            delta = pd.Series([ratio_gate(d2, kappa * v) for d2, v in zip(g["D2"], g["V"])], index=g.index)
            res = backtest.run_gated(pair, delta_series=delta)
            net = res["net"].loc[start:]
            rows.append({"pair": pair, "kappa": kappa, "mean_delta": float(delta.mean()),
                         "net_sharpe": sharpe_ratio(net), "ann_vol": annualised_vol(net),
                         "max_dd": max_drawdown(res["gross"].loc[start:])})
    return pd.DataFrame(rows)


def spectral_gate_weights(backtest: Backtest, agg: str, rob: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gate-S blend per simulation date: weights (dates x tickers) and the block table
    (one row per date and block: D2, V, delta). Uses the cached bootstrap, dated ≤ t."""
    backtest._prepare_bootstrap()
    weights, blocks = {}, []
    for t in backtest.sim_dates:
        elig, M = backtest.covs[t]
        wa = backtest.weights[agg].loc[t, elig].values
        wr = backtest.weights[rob].loc[t, elig].values
        d_boot = backtest._boot(agg, t, len(elig)) - backtest._boot(rob, t, len(elig))
        shrunk, table = spectral_gate(wa - wr, d_boot, M)
        weights[t] = pd.Series(project_long_only(wr + shrunk, M), index=elig)
        blocks += [{"date": t, "block": g, "D2": d2, "V": v, "delta": dl}
                   for g, (d2, v, dl) in enumerate(table)]
    W = pd.DataFrame(weights).T.reindex(columns=backtest.tickers).fillna(0.0)
    return W, pd.DataFrame(blocks)


def run_spectral_gate(backtest: Backtest, res: dict, start) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gate-S against Gate-R on the common period, per pair.

    Returns (performance table, block table, {pair: Gate-S net returns}). The block table
    gives each block's average share of D² and of V and its mean δ: where in the spectrum
    the optimiser's bet sits and where its noise sits.
    """
    perf, spectrum, nets = [], [], {}
    for pair, a, r in backtest.pairs:
        W, blocks = spectral_gate_weights(backtest, a.__name__, r.__name__)
        sim = backtest.simulate(W)
        net_s, net_r = sim["net"].loc[start:], res["net"][(pair, "Gate-R")].loc[start:]
        nets[pair] = net_s
        log_ratio, _, p_var = ledoit_wolf_variance_test(net_s, net_r)
        perf.append({
            "pair": pair,
            "sharpe_gate_r": sharpe_ratio(net_r), "sharpe_gate_s": sharpe_ratio(net_s),
            "vol_gate_r": annualised_vol(net_r), "vol_gate_s": annualised_vol(net_s),
            "max_dd_gate_r": max_drawdown(res["gross"][(pair, "Gate-R")].loc[start:]),
            "max_dd_gate_s": max_drawdown(sim["gross"].loc[start:]),
            "turnover_gate_r": avg_monthly_turnover(res["turnover"][(pair, "Gate-R")].loc[start:]),
            "turnover_gate_s": avg_monthly_turnover(sim["turnover"].loc[start:]),
            "log_var_ratio": log_ratio, "p_variance": p_var,
            "p_sharpe": ledoit_wolf_bootstrap_sharpe_test(net_s, net_r)})
        tot = blocks.groupby("date")[["D2", "V"]].transform("sum")
        blocks = blocks.assign(D2_share=blocks["D2"] / tot["D2"], V_share=blocks["V"] / tot["V"])
        g = blocks.groupby("block")[["D2_share", "V_share", "delta"]].mean()
        spectrum.append(g.assign(pair=pair, months=blocks.groupby("block").size()).reset_index())
    cols = ["pair", "block", "months", "D2_share", "V_share", "delta"]
    return pd.DataFrame(perf), pd.concat(spectrum, ignore_index=True)[cols], nets


def bootstrap_size_check(backtest: Backtest) -> pd.DataFrame:
    """Monte Carlo error of Gate-R's δ from using B bootstrap resamples, per pair.

    The two halves of a date's B resamples are independent given the data, so the δ computed
    from each half differs only by resampling noise: SE(δ with B) ≈ RMS(δ_half1 − δ_half2) / 2.
    """
    rows = []
    for pair, a, r in backtest.pairs:
        an, rn = a.__name__, r.__name__
        g = backtest.ratio_gate_series(an, rn).astype(float)    # also loads the bootstrap
        diff = []
        for t in g.index:
            elig, M = backtest.covs[t]
            db = backtest._boot(an, t, len(elig)) - backtest._boot(rn, t, len(elig))
            h = len(db) // 2
            diff.append(ratio_gate(g.at[t, "D2"], self_disagreement(db[:h], M))
                        - ratio_gate(g.at[t, "D2"], self_disagreement(db[h:], M)))
        diff = np.asarray(diff)
        rows.append({"pair": pair, "B": len(db), "mean_delta": float(g["delta"].mean()),
                     "se_delta": float(np.sqrt(np.mean(diff ** 2)) / 2),
                     "max_abs_half_diff": float(np.abs(diff).max())})
    return pd.DataFrame(rows)


def run_full_costs(backtest: Backtest, res: dict, start, impact_grid=cfg.IMPACT_NEXT50_GRID) -> pd.DataFrame:
    """Net Sharpe of every (pair, variant) under the fuller cost schedule (separate buy and sell
    costs incl. exchange, SEBI and GST charges), plus an extra per-side cost on Nifty Next 50
    names as a market-impact proxy (only when the universe contains them)."""
    next50 = np.array([t in set(cfg.NIFTY_NEXT50_TICKERS) for t in backtest.tickers], float)
    grid = impact_grid if next50.any() else [0.0]
    rows = []
    for (pair, variant), W in res["weights"].items():
        row = {"Pair": pair, "Variant": variant,
               "Net Sharpe (baseline)": sharpe_ratio(res["net"][(pair, variant)].loc[start:])}
        for impact in grid:
            extra = impact * next50
            sim = backtest.simulate(W, costs=(cfg.COST_BUY_FULL + extra, cfg.COST_SELL_FULL + extra))
            row[f"Net Sharpe (full costs, Next50 impact {impact:.2%})"] = sharpe_ratio(sim["net"].loc[start:])
        rows.append(row)
    return pd.DataFrame(rows)


def rf_timevarying(res: dict, rf_monthly: pd.Series, start) -> pd.DataFrame:
    """Average net Sharpe by variant with a time-varying risk-free rate (monthly simple rate per
    calendar month, known at the start of the month), next to the constant-rate baseline,
    with ranks. Months without a rate are dropped."""
    pairs = sorted({p for p, _ in res["net"]})
    variants = list(dict.fromkeys(v for _, v in res["net"]))
    const, tv, months = {}, {}, {}
    for v in variants:
        sr_c, sr_t = [], []
        for p in pairs:
            net = res["net"][(p, v)].loc[start:]
            rf = pd.Series(rf_monthly.reindex(net.index.to_period("M")).values, index=net.index)
            ok = rf.notna()
            sr_c.append(sharpe_ratio(net[ok]))
            sr_t.append(sharpe_ratio(net[ok] - rf[ok], rf_monthly=0.0))
            months[v] = int(ok.sum())
        const[v], tv[v] = np.mean(sr_c), np.mean(sr_t)
    out = pd.DataFrame({"SR (constant rf)": const, "SR (time-varying rf)": tv, "months": months})
    out["Rank (constant)"] = out["SR (constant rf)"].rank(ascending=False).astype(int)
    out["Rank (time-varying)"] = out["SR (time-varying rf)"].rank(ascending=False).astype(int)
    return out


# ---------------------------------------------------------------------------
# H1: Gate-R vs the analytical shrinkage intensity (unconstrained GMV vs 1/N)
# ---------------------------------------------------------------------------
def _gmv_unconstrained(R: np.ndarray) -> np.ndarray:
    S = np.cov(R, rowvar=False)
    w = np.linalg.solve(S, np.ones(S.shape[0]))
    return w / w.sum()


def bps_alpha(R: np.ndarray) -> float:
    """Consistent shrinkage intensity of Bodnar, Parolya & Schmid (2018) toward 1/N.

    R_b = (1 - c)(b'Sb)(1'S^-1 1) - 1,  alpha = (1 - c)R_b / (c + (1 - c)R_b),  c = N/T.
    alpha is the weight on the sample GMV (BPS 2018, eq. 2.12); R_b estimator eq. 2.24,
    plug-in intensity eq. 2.26 (case c < 1). Consistency is checked in tests/test_gate.py.
    """
    T, N = R.shape
    c = N / T
    S = np.cov(R, rowvar=False)
    b, one = np.full(N, 1.0 / N), np.ones(N)
    r_b = (1 - c) * (b @ S @ b) * (one @ np.linalg.solve(S, one)) - 1
    return float(np.clip((1 - c) * r_b / (c + (1 - c) * r_b), 0.0, 1.0))


def run_bps_validation(backtest: Backtest) -> dict:
    """Compare Gate-R's delta with the analytical intensity on the same unconstrained GMV."""
    rows, w_r, w_b = {}, {}, {}
    for t in backtest.sim_dates:
        elig, window = backtest._eligible_window(t)
        R = window.values
        T, N = R.shape
        M = backtest.covs[t][1]
        w, b = _gmv_unconstrained(R), np.full(N, 1.0 / N)
        rng = np.random.default_rng([cfg.BOOT_SEED, int(t.strftime("%Y%m%d"))])
        idx = stationary_bootstrap_indices(T, cfg.BOOT_BLOCK, cfg.BOOT_B, rng)
        d_boot = np.array([_gmv_unconstrained(R[i]) - b for i in idx])
        d = w - b
        delta = ratio_gate(float(d @ M @ d), self_disagreement(d_boot, M))
        alpha = bps_alpha(R)
        rows[t] = {"delta_gate_r": delta, "alpha_bps": alpha, "c": N / T}
        w_r[t] = pd.Series(delta * w + (1 - delta) * b, index=elig)
        w_b[t] = pd.Series(alpha * w + (1 - alpha) * b, index=elig)
    df = pd.DataFrame(rows).T
    frame = lambda x: pd.DataFrame(x).T.reindex(columns=backtest.tickers).fillna(0.0)  # noqa: E731
    net_r, net_b = backtest.simulate(frame(w_r))["net"], backtest.simulate(frame(w_b))["net"]
    summary = pd.Series({
        "corr_delta_alpha": df["delta_gate_r"].corr(df["alpha_bps"]),
        "mean_abs_diff": (df["delta_gate_r"] - df["alpha_bps"]).abs().mean(),
        "mean_delta_gate_r": df["delta_gate_r"].mean(),
        "mean_alpha_bps": df["alpha_bps"].mean(),
        "ann_vol_gate_r": annualised_vol(net_r),
        "ann_vol_bps": annualised_vol(net_b),
        "net_sharpe_gate_r": sharpe_ratio(net_r),
        "net_sharpe_bps": sharpe_ratio(net_b),
    })
    return {"series": df, "summary": summary}


def run_block_length_sensitivity(backtest: Backtest, grid: list[int] = cfg.BOOT_BLOCK_GRID) -> pd.DataFrame:
    """Gate-R net Sharpe (common period, as in Table 1) and mean δ (full period) for each
    mean block length (days) of the stationary bootstrap. Re-runs the bootstrap once per
    block length; the bootstrap cache is neither read nor written."""
    start = backtest.run_gated(backtest.pairs[0][0])["net"].index[0]   # first Gate-P month
    saved_block, saved_cache = cfg.BOOT_BLOCK, backtest.use_cache
    backtest.use_cache = False
    rows = []
    try:
        for block in grid:
            cfg.BOOT_BLOCK = block
            backtest.boot, backtest._gate_r_cache = None, {}
            for pair, _, _ in backtest.pairs:
                res = backtest.run_gate_r(pair)
                rows.append({"pair": pair, "block": block,
                             "gate_r_net_sharpe": sharpe_ratio(res["net"].loc[start:]),
                             "mean_delta": float(res["delta"].mean())})
    finally:
        cfg.BOOT_BLOCK, backtest.use_cache = saved_block, saved_cache
        backtest.boot, backtest._gate_r_cache = None, {}
    return pd.DataFrame(rows).pivot(index="pair", columns="block").reindex([p for p, _, _ in backtest.pairs])


# ---------------------------------------------------------------------------
# Trust validation: does the gate's δ forecast how the optimiser fares next month?
# ---------------------------------------------------------------------------
def _ols_newey_west(y: np.ndarray, x: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on [1, x]; returns (params, Newey-West t-statistics, Bartlett kernel)."""
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = X * (y - X @ beta)[:, None]
    S = u.T @ u
    for lag in range(1, min(lags, len(y) - 1) + 1):
        G = u[lag:].T @ u[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return beta, beta / se


def _monthly_log_rv(daily: pd.Series) -> pd.Series:
    """log of the mean squared daily return in each calendar month (realised variance)."""
    return np.log((daily ** 2).groupby(daily.index.to_period("M")).mean())


def trust_validation(res: dict, lags: int = cfg.TRUST_NW_LAGS) -> pd.DataFrame:
    """Does δ_t forecast the optimiser's realised risk advantage over the next month?

    benefit_{t+1} = log(RV_robust / RV_aggressive) in the holding month after t (positive:
    the optimiser was less risky), scale-free like Gate-R's δ. Per pair: OLS slope of the
    benefit on δ_t with a Newey-West t-statistic, and Spearman correlations for Gate-R and
    Gate-P. δ is dated t and the returns come after t, so there is no look-ahead. The last
    row ranks the pairs: Spearman of each pair's mean δ against its mean benefit.
    """
    rows = []
    for pair, gate_r in res["gate_r"].items():
        benefit = (_monthly_log_rv(res["daily_net"][(pair, "Robust")])
                   - _monthly_log_rv(res["daily_net"][(pair, "Aggressive")]))
        lead = lambda s: pd.Series(s.values, index=s.index.to_period("M") + 1)  # noqa: E731
        df = pd.concat({"benefit": benefit, "delta_r": lead(gate_r["delta"].astype(float)),
                        "delta_p": lead(res["gate"][pair]["delta"].astype(float))}, axis=1)
        df = df.dropna(subset=["benefit", "delta_r"])
        beta, t = _ols_newey_west(df["benefit"].values, df["delta_r"].values, lags)
        rows.append({"pair": pair, "months": len(df), "mean_delta_gate_r": df["delta_r"].mean(),
                     "mean_benefit": df["benefit"].mean(), "slope_gate_r": beta[1], "t_nw_gate_r": t[1],
                     "spearman_gate_r": df["delta_r"].corr(df["benefit"], method="spearman"),
                     "spearman_gate_p": df["delta_p"].corr(df["benefit"], method="spearman")})
    out = pd.DataFrame(rows).set_index("pair")
    out.loc["Across pairs (Spearman of pair means)", "spearman_gate_r"] = (
        out["mean_delta_gate_r"].corr(out["mean_benefit"], method="spearman"))
    return out
