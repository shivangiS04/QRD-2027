"""Monte Carlo evidence for the ratio gate (paper Section 4, Appendix C).

Daily returns come from a one-factor model calibrated to the Nifty 50, so the true
covariance Σ, the noise-free active bet d̄ = E[d̂], the signal S = ‖d̄‖²_Σ and the noise
V = E‖d̂ − d̄‖²_Σ are known. The pair is unconstrained GMV vs 1/N.

Each scenario is a path of monthly windows whose parameters follow a slow sine wave:
  S1  static parameters
  S2  β dispersion changes, total variance per asset fixed  (signal moves, noise ~flat)
  S3  all returns scaled by s_m                              (volatility moves)
On every window we compute Gate-R, Gate-P, the static blend, both standalone strategies
and the oracle δ* = S/(S+V), and score each by the loss L(δ) = ‖δ·d̂ − d̄‖²_Σ (eq. 5).

Calibration uses the full sample on purpose: it sets the simulation design and is never
used for a trading decision.
"""
from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

import config as cfg
from disagreement_gate import (bayesian_block_weights, compute_gate, ratio_gate, self_disagreement,
                               spectral_gate, stationary_bootstrap_indices, tu_zhou_plugin,
                               weighted_pseudo_sample)
from strategies import project_long_only

log = logging.getLogger(__name__)

RULES = ["Gate-R", "Gate-P", "Static", "Aggressive", "Robust", "Oracle"]


def default_settings() -> dict:
    return dict(T=cfg.MC_T, n_grid=cfg.MC_N_GRID, scenarios=cfg.MC_SCENARIOS,
                paths=cfg.MC_PATHS, months=cfg.MC_MONTHS, states=cfg.MC_STATES,
                truth_reps=cfg.MC_TRUTH_REPS, boot_b=cfg.MC_BOOT_B, seed=cfg.MC_SEED)


# ------------------------------------------------------------------ calibration
def calibrate(excess: pd.DataFrame, market: pd.Series) -> dict:
    """Full-sample one-factor fit per stock: β_i, σ_ε,i; and μ_f, σ_f of the market (daily)."""
    beta, sig_eps = [], []
    for col in excess:
        df = pd.concat([excess[col], market], axis=1).dropna()
        if len(df) < cfg.MIN_OBS:
            continue
        y, x = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
        b = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
        resid = y - y.mean() - b * (x - x.mean())
        beta.append(b)
        sig_eps.append(np.std(resid, ddof=2))
    m = market.dropna()
    return {"beta": np.array(beta), "sig_eps": np.array(sig_eps),
            "mu_f": float(m.mean()), "sig_f": float(m.std())}


def draw_universe(calib: dict, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """The calibrated stocks if n matches, else n draws with replacement (Appendix C.2)."""
    k = len(calib["beta"])
    idx = np.arange(k) if n == k else rng.integers(k, size=n)
    return calib["beta"][idx], calib["sig_eps"][idx]


# ------------------------------------------------------------------ scenarios
def sine_levels(months: int, states: int) -> np.ndarray:
    """One full sine cycle over the path, mapped to [0, 1] and discretised to `states` levels."""
    level = (1 + np.sin(2 * np.pi * np.arange(months) / months)) / 2
    return np.round(level * (states - 1)) / (states - 1)


def state_params(scenario: str, level: float, beta, sig_eps, sig_f) -> tuple:
    """(β, σ_ε, scale) for a scenario at sine level ∈ [0, 1]."""
    if scenario == "S1":
        return beta, sig_eps, 1.0
    if scenario == "S2":
        lo, hi = cfg.MC_S2_DISPERSION
        k = lo + level * (hi - lo)
        b = beta.mean() + k * (beta - beta.mean())
        total = sig_f ** 2 * beta ** 2 + sig_eps ** 2
        idio = np.maximum(total - sig_f ** 2 * b ** 2, cfg.MC_MIN_IDIO_SHARE * total)
        return b, np.sqrt(idio), 1.0
    if scenario == "S3":
        lo, hi = cfg.MC_S3_SCALE
        return beta, sig_eps, lo + level * (hi - lo)
    raise ValueError(f"unknown scenario {scenario}")


def true_cov(beta, sig_eps, sig_f, scale=1.0) -> np.ndarray:
    return scale ** 2 * (sig_f ** 2 * np.outer(beta, beta) + np.diag(sig_eps ** 2))


def simulate(rng, beta, sig_eps, mu_f, sig_f, scale, T) -> np.ndarray:
    """T × N daily returns r = s·(β f + ε), f ~ N(μ_f, σ_f²), ε ~ N(0, diag σ_ε²)."""
    f = mu_f + sig_f * rng.standard_normal(T)
    eps = rng.standard_normal((T, len(beta))) * sig_eps
    return scale * (np.outer(f, beta) + eps)


# ------------------------------------------------------------------ estimators
def gmv_unconstrained(R: np.ndarray) -> np.ndarray:
    """Sample-covariance GMV; least squares if the (bootstrap) covariance is singular."""
    S = np.cov(R, rowvar=False)
    one = np.ones(S.shape[0])
    try:
        w = np.linalg.solve(S, one)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(S, one, rcond=None)[0]
    return w / w.sum()


def min_var_long_only(R: np.ndarray) -> np.ndarray:
    """The backtest's long-only minimum-variance rule on the sample covariance."""
    from strategies import min_variance
    return np.asarray(min_variance(pd.DataFrame(R), np.cov(R, rowvar=False)), float)


OPTIMISERS = {"unconstrained": gmv_unconstrained, "long-only": min_var_long_only}


def active_bet(R: np.ndarray, optimiser=gmv_unconstrained) -> np.ndarray:
    return optimiser(R) - 1.0 / R.shape[1]


def truth(rng, params: tuple, mu_f, sig_f, T, reps, optimiser=gmv_unconstrained) -> dict:
    """True Σ, d̄, S, V and δ* from `reps` fresh windows of one parameter state."""
    beta, sig_eps, scale = params
    sigma = true_cov(beta, sig_eps, sig_f, scale)
    d = np.array([active_bet(simulate(rng, beta, sig_eps, mu_f, sig_f, scale, T), optimiser)
                  for _ in range(reps)])
    d_bar = d.mean(axis=0)
    S, V = float(d_bar @ sigma @ d_bar), self_disagreement(d, sigma)
    return {"sigma": sigma, "d_bar": d_bar, "S": S, "V": V, "delta_star": S / (S + V)}


def resamples(R: np.ndarray, boot_b: int, rng, method: str = "stationary") -> list[np.ndarray]:
    """`boot_b` resampled windows: stationary bootstrap rows, or block-Bayesian pseudo-samples."""
    if method == "stationary":
        return [R[i] for i in stationary_bootstrap_indices(len(R), cfg.BOOT_BLOCK, boot_b, rng)]
    if method == "bayesian":
        return [weighted_pseudo_sample(R, w)
                for w in bayesian_block_weights(len(R), cfg.BOOT_BLOCK, boot_b, rng)]
    raise ValueError(f"unknown resampling method {method!r}")


def gate_r(R: np.ndarray, boot_b: int, rng, optimiser=gmv_unconstrained,
           method: str = "stationary") -> tuple:
    """Feasible Gate-R on one window: (d̂, D̂², V̂, δ̂) with the Ledoit–Wolf metric."""
    d = active_bet(R, optimiser)
    M = LedoitWolf().fit(R).covariance_
    v = self_disagreement(np.array([active_bet(X, optimiser) for X in resamples(R, boot_b, rng, method)]), M)
    d2 = float(d @ M @ d)
    return d, d2, v, ratio_gate(d2, v)


# ------------------------------------------------------------------ simulation
def run_cell(calib: dict, scenario: str, n: int, settings: dict) -> pd.DataFrame:
    """All windows for one (scenario, N): one row per path and month."""
    s = settings
    seq = np.random.SeedSequence([s["seed"], s["scenarios"].index(scenario), n])
    rng_universe, rng_truth, rng_sim = (np.random.default_rng(x) for x in seq.spawn(3))
    beta, sig_eps = draw_universe(calib, n, rng_universe)
    mu_f, sig_f = calib["mu_f"], calib["sig_f"]

    levels = sine_levels(s["months"], s["states"]) if scenario != "S1" else np.zeros(s["months"])
    states = {lv: state_params(scenario, lv, beta, sig_eps, sig_f) for lv in np.unique(levels)}
    truths = {lv: truth(rng_truth, p, mu_f, sig_f, s["T"], s["truth_reps"]) for lv, p in states.items()}

    rows = []
    for path in range(s["paths"]):
        d2_hist = []
        for m, lv in enumerate(levels):
            tr, (b, se, scale) = truths[lv], states[lv]
            R = simulate(rng_sim, b, se, mu_f, sig_f, scale, s["T"])
            d, d2, v, delta_r = gate_r(R, s["boot_b"], rng_sim)
            # Gate-P needs H past values (§5.2); rank of D² = rank of D
            delta_p = (compute_gate(d2_hist[-cfg.LOOKBACK_H:], d2, cfg.DELTA_MAX)
                       if len(d2_hist) >= cfg.LOOKBACK_H else np.nan)
            d2_hist.append(d2)
            deltas = {"Gate-R": delta_r, "Gate-P": delta_p, "Static": cfg.STATIC_DELTA,
                      "Aggressive": 1.0, "Robust": 0.0, "Oracle": tr["delta_star"]}
            row = {"scenario": scenario, "N": n, "c": n / s["T"], "path": path, "month": m,
                   "level": lv, "scale": scale, "S": tr["S"], "V": tr["V"],
                   "D2_true": float(d @ tr["sigma"] @ d), "D2_hat": d2, "V_hat": v}
            for rule, dl in deltas.items():
                err = dl * d - tr["d_bar"]
                row[f"delta_{rule}"] = dl
                row[f"loss_{rule}"] = float(err @ tr["sigma"] @ err)
            rows.append(row)
    return pd.DataFrame(rows)


def _cell(args):
    # Small (N ≤ 150) solves are ~70x slower with multithreaded BLAS; parallelism is across cells.
    with threadpool_limits(limits=1):
        return run_cell(*args)


def run(calib: dict, settings: dict | None = None, n_jobs: int | None = cfg.N_JOBS) -> pd.DataFrame:
    s = settings or default_settings()
    jobs = [(calib, sc, n, s) for sc in s["scenarios"] for n in s["n_grid"]]
    if n_jobs == 1:
        frames = [_cell(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            frames = list(ex.map(_cell, jobs))
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ tables
def table_a(df: pd.DataFrame) -> pd.DataFrame:
    """Table A (S1): accuracy of V̂ and the decomposition E[D²] = S + V (Proposition 1)."""
    s1 = df[df.scenario == "S1"].assign(sq_err=lambda x: (x.V_hat - x.V) ** 2)
    g = s1.groupby("N")
    out = pd.DataFrame({
        "c": g.c.first(), "S": g.S.first(), "true V": g.V.first(), "mean V_hat": g.V_hat.mean(),
        "rel. bias": g.V_hat.mean() / g.V.first() - 1,
        "rel. RMSE": np.sqrt(g.sq_err.mean()) / g.V.first(),
        "mean D2 (true Σ)": g.D2_true.mean(), "S + V": g.S.first() + g.V.first(),
    })
    return out.reset_index()


def table_b(df: pd.DataFrame) -> pd.DataFrame:
    """Table B: mean loss of each rule relative to the oracle, by scenario and N.

    Uses the windows where Gate-P exists, so every rule is scored on the same windows (§5.2).
    """
    g = df.dropna(subset=["delta_Gate-P"]).groupby(["scenario", "N"])
    oracle = g["loss_Oracle"].mean()
    out = pd.DataFrame({r: g[f"loss_{r}"].mean() / oracle for r in RULES if r != "Oracle"})
    out.insert(0, "mean delta*", g["delta_Oracle"].mean())
    out.insert(1, "mean delta Gate-R", g["delta_Gate-R"].mean())
    return out.reset_index()


def table_c(df: pd.DataFrame) -> pd.DataFrame:
    """Gate response: correlation of δ with the scenario's sine level (S2, S3)."""
    rows = []
    for (sc, n), x in df[df.scenario != "S1"].groupby(["scenario", "N"]):
        rows.append({"scenario": sc, "N": n,
                     **{f"corr(delta {r}, level)": x[f"delta_{r}"].corr(x.level)
                        for r in ("Oracle", "Gate-R", "Gate-P")}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Table D
D_RULES = ["Gate-R", "Gate-R (κV)", "Tu-Zhou", "Static", "Aggressive", "Robust", "Oracle"]


def _d_truth(args):
    calib, kind, n, s = args
    with threadpool_limits(limits=1):
        seq = np.random.SeedSequence([s["seed"], 99, n, list(OPTIMISERS).index(kind)])
        rng_u, rng_t = (np.random.default_rng(x) for x in seq.spawn(2))
        beta, sig_eps = draw_universe(calib, n, rng_u)
        params = (beta, sig_eps, 1.0)
        return (kind, n), (params, truth(rng_t, params, calib["mu_f"], calib["sig_f"], s["T"],
                                         s["truth_reps"], OPTIMISERS[kind]))


def _d_windows(args):
    calib, kind, n, chunk, params, tr, s = args
    with threadpool_limits(limits=1):
        method = s.get("method", "stationary")
        rng = np.random.default_rng([s["seed"], 98, n, list(OPTIMISERS).index(kind), chunk])
        rows = []
        for _ in range(s["chunk"]):
            R = simulate(rng, *params[:2], calib["mu_f"], calib["sig_f"], 1.0, s["T"])
            d, d2, v, delta_r = gate_r(R, s["boot_b"], rng, OPTIMISERS[kind], method)
            deltas = {"Gate-R": delta_r, "Gate-R (κV)": ratio_gate(d2, cfg.V_SCALE_KAPPA * v),
                      "Tu-Zhou": tu_zhou_plugin(d2, v), "Static": cfg.STATIC_DELTA,
                      "Aggressive": 1.0, "Robust": 0.0, "Oracle": tr["delta_star"]}
            row = {"optimiser": kind, "method": method, "N": n, "S": tr["S"], "V": tr["V"], "V_hat": v}
            for rule, dl in deltas.items():
                err = dl * d - tr["d_bar"]
                row[f"delta_{rule}"], row[f"loss_{rule}"] = dl, float(err @ tr["sigma"] @ err)
            rows.append(row)
        return rows


def run_constraint_check(calib: dict, n_jobs: int | None = cfg.N_JOBS,
                         methods: tuple[str, ...] = ("stationary",)) -> pd.DataFrame:
    """Table D: V̂ accuracy and loss relative to the oracle, unconstrained vs long-only.

    With several `methods` (Table E) every method is scored on the same simulated
    universes and truths; each method draws its own windows from the same seeds.
    """
    s = dict(T=cfg.MC_T, seed=cfg.MC_SEED, truth_reps=cfg.MC_D_TRUTH_REPS,
             boot_b=cfg.MC_D_BOOT_B, chunk=cfg.MC_D_CHUNK)
    cells = [(calib, k, n, s) for k in OPTIMISERS for n in cfg.MC_N_GRID]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        truths = dict(ex.map(_d_truth, cells))
        jobs = [(calib, k, n, c, *truths[(k, n)], {**s, "method": m}) for m in methods
                for k in OPTIMISERS for n in cfg.MC_N_GRID
                for c in range(cfg.MC_D_WINDOWS // cfg.MC_D_CHUNK)]
        df = pd.DataFrame([r for rows in ex.map(_d_windows, jobs) for r in rows])
    keys = ["method", "optimiser", "N"] if len(methods) > 1 else ["optimiser", "N"]
    g = df.groupby(keys, sort=False)
    out = pd.DataFrame({"windows": g.size(), "true V": g.V.first(),
                        "V_hat rel. bias": g.V_hat.mean() / g.V.first() - 1,
                        "V_hat median rel. bias": g.V_hat.median() / g.V.first() - 1,
                        "mean delta*": g["delta_Oracle"].mean(),
                        "mean delta Gate-R": g["delta_Gate-R"].mean(),
                        "mean delta Tu-Zhou": g["delta_Tu-Zhou"].mean()})
    oracle = g["loss_Oracle"].mean()
    for r in D_RULES[:-1]:
        out[f"loss {r}"] = g[f"loss_{r}"].mean() / oracle
    return out.reset_index()


# ------------------------------------------------------------------ Table F
F_RULES = ["Gate-R", "Gate-S", "Aggressive", "Robust", "Oracle"]


def _f_windows(args):
    """Table D's windows and resamples (same seeds), scored for Gate-R and Gate-S."""
    calib, kind, n, chunk, params, tr, s = args
    with threadpool_limits(limits=1):
        opt = OPTIMISERS[kind]
        rng = np.random.default_rng([s["seed"], 98, n, list(OPTIMISERS).index(kind), chunk])
        rows = []
        for _ in range(s["chunk"]):
            R = simulate(rng, *params[:2], calib["mu_f"], calib["sig_f"], 1.0, s["T"])
            d = active_bet(R, opt)
            M = LedoitWolf().fit(R).covariance_
            d_boot = np.array([active_bet(X, opt) for X in resamples(R, s["boot_b"], rng)])
            d_s, _ = spectral_gate(d, d_boot, M)
            if kind == "long-only":    # the backtest's rule: keep the blend long-only
                d_s = project_long_only(1.0 / n + d_s, M) - 1.0 / n
            delta_r = ratio_gate(float(d @ M @ d), self_disagreement(d_boot, M))
            bets = {"Gate-R": delta_r * d, "Gate-S": d_s, "Aggressive": d, "Robust": 0.0 * d,
                    "Oracle": tr["delta_star"] * d}
            row = {"optimiser": kind, "N": n}
            for rule, x in bets.items():
                err = x - tr["d_bar"]
                row[f"loss_{rule}"] = float(err @ tr["sigma"] @ err)
            rows.append(row)
        return rows


def run_spectral_check(calib: dict, n_jobs: int | None = cfg.N_JOBS) -> pd.DataFrame:
    """Table F: loss of Gate-S and Gate-R relative to the oracle scalar δ*, on Table D's design.

    A ratio below 1 means the rule beats the best single δ. The last columns are the paired
    loss difference Gate-S − Gate-R over the (independent) windows and its t-statistic.
    """
    s = dict(T=cfg.MC_T, seed=cfg.MC_SEED, truth_reps=cfg.MC_D_TRUTH_REPS,
             boot_b=cfg.MC_D_BOOT_B, chunk=cfg.MC_D_CHUNK)
    cells = [(calib, k, n, s) for k in OPTIMISERS for n in cfg.MC_N_GRID]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        truths = dict(ex.map(_d_truth, cells))
        jobs = [(calib, k, n, c, *truths[(k, n)], s) for k in OPTIMISERS for n in cfg.MC_N_GRID
                for c in range(cfg.MC_D_WINDOWS // cfg.MC_D_CHUNK)]
        df = pd.DataFrame([r for rows in ex.map(_f_windows, jobs) for r in rows])
    df["gap"] = df["loss_Gate-S"] - df["loss_Gate-R"]
    g = df.groupby(["optimiser", "N"], sort=False)
    oracle = g["loss_Oracle"].mean()
    out = pd.DataFrame({"windows": g.size()})
    for r in F_RULES[:-1]:
        out[f"loss {r}"] = g[f"loss_{r}"].mean() / oracle
    out["Gate-S − Gate-R"] = g["gap"].mean() / oracle
    out["t-stat"] = g["gap"].mean() / (g["gap"].std(ddof=1) / np.sqrt(g.size()))
    return out.reset_index()


# ------------------------------------------------------------------ entry point
def load_calibration() -> dict:
    from data_loader import compute_returns, load_index, load_prices
    excess = compute_returns(load_prices()) - cfg.RF_DAILY
    index = load_index()
    market = (index.pct_change().dropna() - cfg.RF_DAILY) if index is not None else excess.mean(axis=1)
    return calibrate(excess, market.reindex(excess.index))


def main(settings: dict | None = None) -> dict:
    t0 = time.time()
    calib = load_calibration()
    log.info("Calibrated %d stocks: mean β %.2f, σ_f %.4f", len(calib["beta"]),
             calib["beta"].mean(), calib["sig_f"])
    df = run(calib, settings)
    tables = {"tableA_mc_v_accuracy": table_a(df), "tableB_mc_loss": table_b(df),
              "tableC_mc_gate_response": table_c(df)}
    for name, t in tables.items():
        t.to_csv(cfg.RESULTS_DIR / f"{name}.csv", index=False, float_format="%.6g")
    pd.to_pickle({"windows": df, "calibration": calib, "settings": settings or default_settings()},
                 cfg.MC_RESULTS_PICKLE)
    log.info("Monte Carlo done in %.1fs", time.time() - t0)
    return tables


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Σ, δ on Windows consoles
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if "--resampler-check" in sys.argv:    # Table E: Table D design for each resampling method
        t0 = time.time()
        tE = run_constraint_check(load_calibration(), methods=tuple(cfg.MC_E_METHODS))
        tE.to_csv(cfg.RESULTS_DIR / "tableE_mc_resampler.csv", index=False, float_format="%.6g")
        print(tE.round(4).to_string(index=False), f"\n{time.time() - t0:.0f}s")
        sys.exit(0)
    if "--spectral-check" in sys.argv:     # Table F: Gate-S against Gate-R on Table D's windows
        t0 = time.time()
        tF = run_spectral_check(load_calibration())
        tF.to_csv(cfg.RESULTS_DIR / "tableF_mc_spectral.csv", index=False, float_format="%.6g")
        print(tF.round(4).to_string(index=False), f"\n{time.time() - t0:.0f}s")
        sys.exit(0)
    if "--constraint-check" in sys.argv:   # Table D only (~1-2 h); Tables A-C take ~12 h
        t0 = time.time()
        tD = run_constraint_check(load_calibration())
        tD.to_csv(cfg.RESULTS_DIR / "tableD_mc_constraint.csv", index=False, float_format="%.6g")
        print(tD.round(4).to_string(index=False), f"\n{time.time() - t0:.0f}s")
        sys.exit(0)
    for name, t in main().items():
        print(f"\n{name}\n{t.round(4).to_string(index=False)}")
