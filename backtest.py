"""Monthly-rebalanced backtest of aggressive, robust, static and disagreement-gated portfolios."""
from __future__ import annotations

import hashlib
import logging
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

import config as cfg
from data_loader import compute_returns
from disagreement_gate import (DISTANCES, blend_weights, compute_gate, ratio_gate,
                               self_disagreement, stationary_bootstrap_indices, tu_zhou_plugin)

log = logging.getLogger(__name__)


def _label(fn) -> str:
    return cfg.STRATEGY_LABELS.get(fn.__name__, fn.__name__)


def _valid_weights(w) -> bool:
    return bool(np.all(np.isfinite(w)) and np.all(w >= -1e-10) and abs(w.sum() - 1) < 1e-6)


def _bootstrap_weights(args: tuple) -> tuple[pd.Timestamp, dict[str, np.ndarray], dict[str, int]]:
    """Worker: re-run each strategy on B stationary-bootstrap resamples of one window.

    Returns (date, {strategy: B x N weights}, {strategy: resamples that fell back to 1/N}).
    Fallbacks matter for V: a rule that switches to 1/N in some resamples looks noisier.
    Module-level so it can be pickled.
    """
    t, window, names, B, block, seed = args
    import strategies as strat
    threadpool_limits(limits=1)   # small solves: multithreaded BLAS is far slower; parallel across dates
    rng = np.random.default_rng([seed, int(t.strftime("%Y%m%d"))])
    idx = stationary_bootstrap_indices(len(window), block, B, rng)
    n = window.shape[1]
    out = {name: np.empty((B, n)) for name in names}
    strat.FALLBACK_COUNTS.clear()   # per worker process; counts the optimisers' own fallbacks
    failed = dict.fromkeys(names, 0)
    for b in range(B):
        wb = window.iloc[idx[b]]
        cov = np.cov(wb.values, rowvar=False)   # optimisers use the sample covariance (§5.4)
        for name in names:
            try:
                w = np.asarray(getattr(strat, name)(wb, cov), float)
                if not _valid_weights(w):
                    raise ValueError("invalid weights")
            except Exception:  # noqa: BLE001
                w = np.full(n, 1.0 / n)
                failed[name] += 1
            out[name][b] = w
    fallbacks = {name: failed[name] + strat.FALLBACK_COUNTS.get(name, 0) for name in names}
    return t, out, fallbacks


class Backtest:
    """
    Parameters
    ----------
    prices : DataFrame of daily adjusted closes (date index, ticker columns).
    pairs  : list of (pair_name, aggressive_fn, robust_fn).

    Timing: weights are formed at the close of each month-end trading day t from
    data up to and including t, then held (drifting, buy-and-hold) over the
    following month. Monthly returns are compounded from daily portfolio returns.
    """

    def __init__(self, prices: pd.DataFrame, pairs: list[tuple[str, Callable, Callable]],
                 use_cache: bool = True, delta_max: float = cfg.DELTA_MAX,
                 lookback: int = cfg.LOOKBACK_H, members: pd.DataFrame | None = None) -> None:
        self.prices = prices.loc[cfg.START_DATE: cfg.END_DATE]
        self.returns = compute_returns(self.prices)
        self.tickers = list(self.returns.columns)
        self.pairs = pairs
        self.delta_max = delta_max
        self.lookback = lookback
        self.use_cache = use_cache
        self.members = members   # optional bool (dates x tickers): eligible only while an index member

        self.strategies = {}
        for _, a, r in pairs:
            self.strategies[a.__name__] = a
            self.strategies[r.__name__] = r

        idx = self.returns.index
        self.month_ends = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max().tolist()

        self.weights: dict[str, pd.DataFrame] = {}
        self.covs: dict[pd.Timestamp, tuple[list[str], np.ndarray]] = {}
        self._prepare_weights()
        self._prepare_holding_periods()
        self._dist_cache: dict = {}
        self._gate_r_cache: dict = {}
        self.boot: dict | None = None   # filled lazily by _prepare_bootstrap()
        self.boot_fallbacks: pd.DataFrame | None = None   # dates x strategies, resamples that fell back

    # ------------------------------------------------------------------ weights
    def _cache_key(self) -> str:
        h = hashlib.sha256()
        h.update(cfg.CACHE_VERSION.encode())
        h.update(",".join(self.tickers).encode())
        h.update(str(self.returns.shape).encode())
        h.update(str(self.returns.index[[0, -1]].tolist()).encode())
        h.update(f"{np.nansum(self.returns.values):.10f}".encode())
        h.update(",".join(sorted(self.strategies)).encode())
        h.update(f"{cfg.COV_WINDOW}-{cfg.MIN_OBS}-{cfg.RF_ANNUAL}".encode())
        if self.members is not None:   # editing the membership file must not reuse stale weights
            h.update(pd.util.hash_pandas_object(self.members.astype(int), index=True).values.tobytes())
            h.update(",".join(self.members.columns).encode())
        return h.hexdigest()

    def _eligible_window(self, t: pd.Timestamp) -> tuple[list[str] | None, pd.DataFrame | None]:
        loc = self.returns.index.get_loc(t)
        window = self.returns.iloc[max(0, loc - cfg.COV_WINDOW + 1): loc + 1]
        price_t = self.prices.loc[t]
        counts = window.notna().sum()
        zero_frac = window.eq(0).sum() / counts.clip(lower=1)
        member = (self.members.reindex(index=[t], columns=self.tickers, fill_value=False).iloc[0]
                  if self.members is not None else None)   # membership as of t only: no look-ahead
        elig = [c for c in self.tickers
                if counts[c] >= cfg.MIN_OBS and zero_frac[c] < 0.5   # guard against stale data
                and np.isfinite(price_t.get(c, np.nan))
                and (member is None or bool(member[c]))]
        if len(elig) < 2:
            return None, None
        w = window[elig].dropna(how="any")
        if len(w) < cfg.MIN_OBS:
            w = window[elig].fillna(0.0)
        return elig, w

    def _prepare_weights(self) -> None:
        key = self._cache_key()
        if self.use_cache and cfg.WEIGHTS_CACHE.exists():
            try:
                with open(cfg.WEIGHTS_CACHE, "rb") as f:
                    blob = pickle.load(f)
                if blob.get("key") == key:
                    self.weights, self.covs = blob["weights"], blob["covs"]
                    self.rebal_dates = blob["rebal_dates"]
                    self.fallbacks = blob.get("fallbacks", {})
                    log.info("Loaded cached weights (%d rebalance dates).", len(self.rebal_dates))
                    return
            except Exception as exc:  # noqa: BLE001
                log.warning("Weight cache unreadable (%s); recomputing.", exc)

        import strategies as strat
        strat.FALLBACK_COUNTS.clear()
        rows = {name: {} for name in self.strategies}
        rebal_dates = []
        first_full = self.returns.index[cfg.COV_WINDOW - 1]   # §5.2: first full window
        for t in self.month_ends:
            if t < first_full:
                continue
            elig, window = self._eligible_window(t)
            if elig is None:
                continue
            metric = LedoitWolf().fit(window.values).covariance_   # metric M for D² and V (§3.7)
            sample_cov = np.cov(window.values, rowvar=False)     # optimisers' input (§5.4)
            self.covs[t] = (elig, metric)
            rebal_dates.append(t)
            for name, fn in self.strategies.items():
                try:
                    w = np.asarray(fn(window, sample_cov), float)
                    if not _valid_weights(w):
                        raise ValueError("invalid weights")
                except Exception as exc:  # noqa: BLE001
                    log.warning("%s failed at %s (%s); using equal weight", name, t.date(), exc)
                    strat.FALLBACK_COUNTS[name] = strat.FALLBACK_COUNTS.get(name, 0) + 1
                    w = np.full(len(elig), 1.0 / len(elig))
                rows[name][t] = pd.Series(w, index=elig)
        self.rebal_dates = rebal_dates
        self.weights = {n: pd.DataFrame(r).T.reindex(columns=self.tickers).fillna(0.0)
                        for n, r in rows.items()}
        self.fallbacks = dict(strat.FALLBACK_COUNTS)
        if self.use_cache:   # use_cache=False (tests, sensitivity runs) must not overwrite the cache
            with open(cfg.WEIGHTS_CACHE, "wb") as f:
                pickle.dump({"key": key, "weights": self.weights, "covs": self.covs,
                             "rebal_dates": self.rebal_dates, "fallbacks": self.fallbacks}, f)
        log.info("Computed and cached weights for %d rebalance dates.", len(rebal_dates))

    # ------------------------------------------------------------ bootstrap
    def _prepare_bootstrap(self) -> None:
        """Bootstrap weights of every non-constant strategy at every simulation date."""
        if self.boot is not None:
            return
        key = f"{self._cache_key()}-{cfg.BOOT_B}-{cfg.BOOT_BLOCK}-{cfg.BOOT_SEED}"
        # Local cache written only by this code (data/ is git-ignored); never load foreign pickles.
        if self.use_cache and cfg.BOOT_CACHE.exists():
            try:
                with open(cfg.BOOT_CACHE, "rb") as f:
                    blob = pickle.load(f)
                if blob.get("key") == key:
                    self.boot = blob["boot"]
                    self.boot_fallbacks = blob.get("fallbacks")   # None for caches written before counting
                    log.info("Loaded cached bootstrap weights (%d dates).", len(self.boot))
                    return
            except Exception as exc:  # noqa: BLE001
                log.warning("Bootstrap cache unreadable (%s); recomputing.", exc)

        names = [n for n in self.strategies if n != "equal_weight"]
        jobs = []
        for t in self.sim_dates:
            _, window = self._eligible_window(t)
            jobs.append((t, window, names, cfg.BOOT_B, cfg.BOOT_BLOCK, cfg.BOOT_SEED))
        log.info("Bootstrapping %d strategies x %d dates x B=%d ...", len(names), len(jobs), cfg.BOOT_B)
        with ProcessPoolExecutor(max_workers=cfg.N_JOBS) as pool:
            results = list(pool.map(_bootstrap_weights, jobs))
        self.boot = {t: w for t, w, _ in results}
        self.boot_fallbacks = pd.DataFrame({t: fb for t, _, fb in results}).T
        log.info("Bootstrap fallbacks to 1/N (resamples, all dates): %s",
                 self.boot_fallbacks.sum().to_dict())
        if self.use_cache:
            with open(cfg.BOOT_CACHE, "wb") as f:
                pickle.dump({"key": key, "boot": self.boot, "fallbacks": self.boot_fallbacks}, f)

    def _boot(self, name: str, t, n: int) -> np.ndarray:
        """B x N bootstrap weights; constant 1/N for equal weight."""
        if name == "equal_weight":
            return np.full((cfg.BOOT_B, n), 1.0 / n)
        return self.boot[t][name]

    def ratio_gate_series(self, agg: str, rob: str) -> pd.DataFrame:
        """Gate-R per simulation date: D2 (cross), V (self) and delta = max(0, 1 - V/D2)."""
        key = (agg, rob)
        if key not in self._gate_r_cache:
            self._prepare_bootstrap()
            rows = {}
            for t in self.sim_dates:
                elig, M = self.covs[t]
                d = self.weights[agg].loc[t, elig].values - self.weights[rob].loc[t, elig].values
                d2 = float(d @ M @ d)
                v = self_disagreement(self._boot(agg, t, len(elig)) - self._boot(rob, t, len(elig)), M)
                rows[t] = {"D2": d2, "V": v, "delta": ratio_gate(d2, v)}
            self._gate_r_cache[key] = pd.DataFrame(rows).T
        return self._gate_r_cache[key]

    # ------------------------------------------------------ holding periods
    def _prepare_holding_periods(self) -> None:
        oos = pd.Timestamp(cfg.OOS_START)
        pre = [d for d in self.rebal_dates if d < oos]
        post = [d for d in self.rebal_dates if d >= oos]
        sim_dates = (pre[-1:] + post)[:-1]  # last month-end has no holding period
        self.sim_dates = sim_dates
        self.holding = []
        all_dates = self.rebal_dates
        for t in sim_dates:
            t_next = all_dates[all_dates.index(t) + 1]
            R = self.returns.loc[(self.returns.index > t) & (self.returns.index <= t_next)]
            self.holding.append((t, t_next, R.index, np.nan_to_num(R.values, nan=0.0)))
        self.month_index = pd.DatetimeIndex([h[1] for h in self.holding])

    # ------------------------------------------------------------ simulate
    def simulate(self, weights: pd.DataFrame,
                 costs: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
        """Buy-and-hold within month, rebalance at month-end; costs on turnover.

        `costs` = (buy, sell): per-asset cost per side as fractions of traded value, in
        `self.tickers` order. Default: TC_ROUNDTRIP / 2 on every unit of one-way turnover.
        """
        W = weights.reindex(index=self.sim_dates, columns=self.tickers)
        live = W.notna().all(axis=1).values   # rules needing history (Gate-P) start later
        W = W.fillna(0.0).values
        gross, net, turn, daily, months = [], [], [], [], []
        prev_drift = None
        for k, (t, t_next, days, R) in enumerate(self.holding):
            if not live[k]:
                continue
            w = W[k]
            # Initial portfolio set-up is excluded from turnover.
            to = 0.0 if prev_drift is None else float(np.abs(w - prev_drift).sum())
            if costs is None or prev_drift is None:
                tc = to * cfg.TC_ROUNDTRIP / 2.0
            else:
                dw = w - prev_drift
                tc = float(np.clip(dw, 0, None) @ costs[0] + np.clip(-dw, 0, None) @ costs[1])
            cum = np.cumprod(1.0 + R, axis=0)
            V = cum @ w
            d = V / np.concatenate([[1.0], V[:-1]]) - 1.0
            g = V[-1] - 1.0
            prev_drift = w * cum[-1] / V[-1] if V[-1] > 0 else w
            d_net = d.copy()
            d_net[0] = (1 + d_net[0]) * (1 - tc) - 1
            gross.append(g)
            net.append((1 + g) * (1 - tc) - 1)
            turn.append(to)
            daily.append(pd.Series(d_net, index=days))
            months.append(t_next)
        idx = pd.DatetimeIndex(months)
        return {
            "gross": pd.Series(gross, index=idx),
            "net": pd.Series(net, index=idx),
            "turnover": pd.Series(turn, index=idx),
            "daily_net": pd.concat(daily) if daily else pd.Series(dtype=float, index=pd.DatetimeIndex([])),
            "weights": pd.DataFrame(W[live], index=pd.DatetimeIndex(self.sim_dates)[live], columns=self.tickers),
        }

    # ------------------------------------------------------------ gate
    def disagreement_series(self, agg: str, rob: str, distance: str = "tracking_error") -> pd.Series:
        key = (agg, rob, distance)
        if key not in self._dist_cache:
            fn = DISTANCES[distance]
            vals = {}
            for t in self.rebal_dates:
                elig, cov = self.covs[t]
                wa = self.weights[agg].loc[t, elig].values
                wr = self.weights[rob].loc[t, elig].values
                vals[t] = fn(wa, wr, cov)
            self._dist_cache[key] = pd.Series(vals)
        return self._dist_cache[key]

    @staticmethod
    def gate_from_signal(signal: pd.Series, delta_max: float, lookback: int) -> pd.DataFrame:
        """Trailing-window percentile gate on any signal (D_t, vol, residual...)."""
        from disagreement_gate import percentile_rank
        vals = signal.values
        p, delta = [], []
        for i in range(len(vals)):
            hist = vals[max(0, i - lookback): i]
            hist = hist[np.isfinite(hist)]
            if len(hist) < lookback or not np.isfinite(vals[i]):   # Gate-P needs H past values (§5.2)
                p.append(np.nan)
                delta.append(np.nan)
            else:
                p.append(percentile_rank(hist, vals[i]))
                delta.append(compute_gate(list(hist), vals[i], delta_max))
        return pd.DataFrame({"D": vals, "p": p, "delta": delta}, index=signal.index)

    def blend(self, agg: str, rob: str, delta: pd.Series) -> pd.DataFrame:
        dates = self.sim_dates
        Wa = self.weights[agg].loc[dates]
        Wr = self.weights[rob].loc[dates]
        d = delta.reindex(dates).values[:, None]
        return pd.DataFrame(blend_weights(Wa.values, Wr.values, d), index=dates, columns=self.tickers)

    def run_gated(self, pair_name: str, delta_max: float | None = None, lookback: int | None = None,
                  distance: str = "tracking_error", delta_series: pd.Series | None = None) -> dict:
        """Gate-P (percentile of raw disagreement), or any supplied delta series."""
        _, a, r = next(p for p in self.pairs if p[0] == pair_name)
        delta_max = self.delta_max if delta_max is None else delta_max
        lookback = self.lookback if lookback is None else lookback
        if delta_series is None:
            gate = self.gate_from_signal(self.disagreement_series(a.__name__, r.__name__, distance),
                                         delta_max, lookback)
            delta_series = gate["delta"]
        else:
            gate = None
        res = self.simulate(self.blend(a.__name__, r.__name__, delta_series))
        res["gate"] = gate
        res["delta"] = delta_series.reindex(self.sim_dates)
        return res

    def run_gate_r(self, pair_name: str) -> dict:
        _, a, r = next(p for p in self.pairs if p[0] == pair_name)
        gate = self.ratio_gate_series(a.__name__, r.__name__)
        res = self.simulate(self.blend(a.__name__, r.__name__, gate["delta"]))
        res["gate"], res["delta"] = gate, gate["delta"]
        return res

    # ------------------------------------------------------------ main
    def run_full(self) -> dict:
        out = {k: {} for k in ("net", "gross", "turnover", "daily_net", "weights")}
        out["gate"], out["gate_r"] = {}, {}
        const = lambda x: pd.Series(x, index=self.sim_dates)  # noqa: E731
        for pair_name, a, r in self.pairs:
            an, rn = a.__name__, r.__name__
            gate = self.gate_from_signal(self.disagreement_series(an, rn), self.delta_max, self.lookback)
            gate_r = self.ratio_gate_series(an, rn)
            out["gate"][pair_name], out["gate_r"][pair_name] = gate, gate_r
            variants = {
                "Aggressive": self.weights[an].loc[self.sim_dates],
                "Robust": self.weights[rn].loc[self.sim_dates],
                "Static": self.blend(an, rn, const(cfg.STATIC_DELTA)),
                "Gate-P": self.blend(an, rn, gate["delta"]),
                "Gate-R": self.blend(an, rn, gate_r["delta"]),
                "Tu-Zhou": self.blend(an, rn, pd.Series(
                    [tu_zhou_plugin(d2, v) for d2, v in zip(gate_r["D2"], gate_r["V"])], index=gate_r.index)),
                "Matched": self.blend(an, rn, const(float(gate_r["delta"].mean()))),
            }
            for v, W in variants.items():
                sim = self.simulate(W)
                for k in ("net", "gross", "turnover", "daily_net", "weights"):
                    out[k][(pair_name, v)] = sim[k]
        out["fallbacks"] = self.fallbacks
        out["boot_fallbacks"] = self.boot_fallbacks
        out["n_assets"] = pd.Series({t: len(self.covs[t][0]) for t in self.sim_dates})
        return out

    def run(self) -> dict:
        """Dict of monthly net-of-cost return Series keyed by (pair, variant)."""
        return self.run_full()["net"]
