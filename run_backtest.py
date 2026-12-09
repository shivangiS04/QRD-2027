"""End-to-end driver: data -> backtest -> robustness -> tables -> figures -> summary."""
from __future__ import annotations

import logging
import pickle
import sys
import time
from typing import Callable

import pandas as pd

import config as cfg
import generate_figures
import generate_tables
import robustness
from backtest import Backtest
from data_loader import (load_india_vix, load_index, load_membership, load_prices, membership_mask,
                         validate_membership)
from strategies import AGGRESSIVE, ROBUST


def setup_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # δ, ², √ on Windows consoles
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[
        logging.FileHandler(cfg.RESULTS_DIR / "backtest.log", mode="w"),
        logging.StreamHandler(),
    ])
    # Optimiser fallbacks go to the log file only; counts are printed in the summary.
    logging.getLogger("strategies").propagate = True
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            h.setLevel(logging.INFO)
            h.addFilter(lambda r: r.name != "strategies")


def build_pairs() -> list[tuple[str, Callable, Callable]]:
    return [(f"{cfg.STRATEGY_LABELS[a.__name__]} vs {cfg.STRATEGY_LABELS[r.__name__]}", a, r)
            for a in AGGRESSIVE for r in ROBUST]


def save_csvs(res: dict) -> None:
    out = cfg.RESULTS_DIR
    flat = lambda d: pd.DataFrame({f"{p}|{v}": s for (p, v), s in d.items()})  # noqa: E731
    flat(res["net"]).to_csv(out / "monthly_returns_net.csv", float_format="%.8f")
    flat(res["gross"]).to_csv(out / "monthly_returns_gross.csv", float_format="%.8f")
    flat(res["turnover"]).to_csv(out / "monthly_turnover.csv", float_format="%.8f")
    pd.concat({p: g for p, g in res["gate"].items()}, axis=1).to_csv(out / "gate_series.csv", float_format="%.8f")
    pd.concat({p: g for p, g in res["gate_r"].items()}, axis=1).to_csv(out / "gate_r_series.csv", float_format="%.10f")
    res["n_assets"].to_csv(out / "n_assets.csv", header=["n_assets"])
    if res.get("boot_fallbacks") is not None:   # None when loaded from a cache written before counting
        res["boot_fallbacks"].to_csv(out / "bootstrap_fallbacks.csv")


def main() -> None:
    setup_logging()
    log = logging.getLogger("run_backtest")
    t0 = time.time()

    prices = load_prices()
    index_prices = load_index()
    india_vix = load_india_vix()
    log.info("Universe %s | prices: %d days x %d tickers (%s to %s)", cfg.UNIVERSE, *prices.shape,
             prices.index.min().date(), prices.index.max().date())

    members = None
    if cfg.PIT:
        spells = load_membership()
        check = validate_membership(spells, prices.index, cfg.MEMBERSHIP_SIZE, prices)
        log.info("Point-in-time membership: %d spells, %d bad, %d overlapping, %d month-ends with "
                 "!= %d members, price coverage %.1f%% of member-days", len(spells),
                 len(check["bad_spells"]), len(check["overlaps"]), len(check["wrong_size"]),
                 cfg.MEMBERSHIP_SIZE, 100 * check["coverage"])
        members = membership_mask(spells, prices.index, prices.columns)

    pairs = build_pairs()
    bt = Backtest(prices, pairs, members=members)
    res = bt.run_full()
    log.info("Main backtest done (%.1fs)", time.time() - t0)

    res["robustness"] = {
        "delta_sensitivity": robustness.run_sensitivity_delta_max(bt, cfg.DELTA_MAX_GRID),
        "lookback_sensitivity": robustness.run_sensitivity_lookback(bt, cfg.LOOKBACK_GRID),
        "alt_distances": robustness.run_alternative_distances(bt),
        "vol_proxy": robustness.run_volatility_proxy_test(bt, prices, index_prices, india_vix),
        "bps_validation": robustness.run_bps_validation(bt),
    }
    log.info("Robustness done (%.1fs)", time.time() - t0)

    with open(cfg.RESULTS_PICKLE, "wb") as f:
        pickle.dump(res, f)
    save_csvs(res)
    tables = generate_tables.main(res)
    generate_figures.main(res)

    print_summary(res, tables, bt)
    log.info("Finished in %.1fs", time.time() - t0)


def print_summary(res: dict, tables: dict, bt: Backtest) -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    t1 = tables["table1"]
    print("\n" + "=" * 100)
    print(f"Universe: {cfg.UNIVERSE} | OOS: {bt.month_index[0].date()} to {bt.month_index[-1].date()} "
          f"({len(bt.month_index)} months) | universe {bt.returns.shape[1]} tickers, "
          f"{int(res['n_assets'].min())}-{int(res['n_assets'].max())} eligible per month")
    print(f"Gate-R: B={cfg.BOOT_B}, block={cfg.BOOT_BLOCK}d | Gate-P: δ_max={cfg.DELTA_MAX}, H={cfg.LOOKBACK_H}m | "
          f"TC round-trip={cfg.TC_ROUNDTRIP:.3%}, rf={cfg.RF_ANNUAL:.1%}")
    print(f"Optimiser fallbacks to EW: {res['fallbacks'] or 'none'}")
    bf = res.get("boot_fallbacks")
    if bf is not None:
        print(f"Bootstrap fallbacks to EW (share of {cfg.BOOT_B} resamples, mean over dates): "
              f"{(bf.mean() / cfg.BOOT_B).round(4).to_dict()}")
    else:
        print("Bootstrap fallbacks: not recorded (bootstrap cache predates counting; delete it to recount)")
    print("=" * 100)

    main = cfg.MAIN_VARIANT
    for metric in ("Net Sharpe", "Ann. Vol"):
        print(f"\n{metric} by pair and variant:")
        piv = t1.pivot(index="Pair", columns="Variant", values=metric)[cfg.VARIANTS]
        others = piv[["Aggressive", "Robust", "Static"]]
        best = others.max(axis=1) if metric == "Net Sharpe" else others.min(axis=1)
        piv[f"{main} - best other"] = piv[main] - best
        print(piv.round(3).to_string())

    prim = t1[t1.Pair == cfg.PRIMARY_PAIR].set_index("Variant")
    print(f"\nPrimary pair ({cfg.PRIMARY_PAIR}):")
    print(prim.drop(columns="Pair").round(4).to_string())

    t2 = tables["table2"]
    sig = t2[t2["p-value"] < 0.05]
    print(f"\nLedoit-Wolf Sharpe tests: {len(sig)}/{len(t2)} comparisons significant at 5%")
    if len(sig):
        print(sig[["Pair", "Comparison", "SR Diff", "z", "p-value"]].round(3).to_string(index=False))

    t3 = tables["table3"]
    print(f"\nDeflated Sharpe ({main}, {int(t3['N trials'].iloc[0])} distinct trials):")
    print(t3[t3.Variant == main][["Pair", "SR (ann.)", "DSR"]].round(3).to_string(index=False))

    rob = res["robustness"]
    r2 = rob["vol_proxy"]["r2"]
    print("\nVol-proxy test — mean R² on realised vol + India VIX: "
          f"D_t {r2['R2_D'].mean():.3f} | δ Gate-P {r2['R2_delta_gate_p'].mean():.3f} | "
          f"δ Gate-R {r2['R2_delta_gate_r'].mean():.3f}")
    if "R2_D_proxy" in r2:
        print("Vol-proxy test — mean R² on realised vol + VIX proxy: "
              f"D_t {r2['R2_D_proxy'].mean():.3f} | δ Gate-P {r2['R2_delta_gate_p_proxy'].mean():.3f} | "
              f"δ Gate-R {r2['R2_delta_gate_r_proxy'].mean():.3f}")
    print(rob["vol_proxy"]["performance"].round(3).to_string())
    print("\nGate-R vs analytical intensity (unconstrained GMV vs 1/N):")
    print(rob["bps_validation"]["summary"].round(4).to_string())
    print("\nMean Gate-R δ by pair:")
    print(tables["table12"].round(3).to_string())
    print("\nGate-P δ_max sensitivity (net Sharpe):")
    print(rob["delta_sensitivity"].round(3).to_string())
    print("\nGate-P lookback sensitivity (net Sharpe):")
    print(rob["lookback_sensitivity"].round(3).to_string())
    print(f"\nResults in {cfg.RESULTS_DIR}/, figures in {cfg.FIGURES_DIR}/")


if __name__ == "__main__":
    main()
