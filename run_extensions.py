"""Robustness extensions -> results/[nifty100/]ext_*.csv. The main specification is unchanged.

Turnover-aware Gate-R (EWMA / no-trade band), Gate-R with κ-scaled V, Gate-S (Gate-R applied
block by block across the spectrum of M), the Monte Carlo error
of δ from using B bootstrap resamples, the fuller Indian
cost schedule with a Nifty Next 50 impact grid, and (if data/rf_india_91d.csv exists) a
time-varying risk-free rate. Reuses the weight and bootstrap caches (as run_backtest.py does)
and never writes the results pickle.
    python run_extensions.py
    QRD_UNIVERSE=nifty100 python run_extensions.py
"""
from __future__ import annotations

import logging
import sys
import time

import pandas as pd

import config as cfg
import robustness
from backtest import Backtest
from data_loader import load_prices, load_rf_series
from generate_tables import common_start
from metrics import average_sharpe_diff_test, average_vol_diff_test
from run_backtest import build_pairs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("strategies").setLevel(logging.ERROR)
    t0 = time.time()
    bt = Backtest(load_prices(), build_pairs())
    res = bt.run_full()
    start = common_start(res)
    out = cfg.RESULTS_DIR
    pd.set_option("display.width", 160)

    ta = robustness.run_turnover_aware(bt, start)
    ta.to_csv(out / "ext_turnover_aware.csv", index=False, float_format="%.6f")
    print("\nTurnover-aware Gate-R, averages over pairs:")
    print(ta.groupby("rule", sort=False)[["net_sharpe", "avg_turnover", "mean_delta"]].mean().round(4).to_string())

    vs = robustness.run_v_scale(bt, start)
    vs.to_csv(out / "ext_v_scale.csv", index=False, float_format="%.6f")
    print("\nGate-R with V scaled by kappa, averages over pairs:")
    print(vs.groupby("kappa")[["mean_delta", "net_sharpe", "ann_vol", "max_dd"]].mean().round(4).to_string())

    sg, blocks, nets = robustness.run_spectral_gate(bt, res, start)
    sg.to_csv(out / "ext_spectral_gate.csv", index=False, float_format="%.6f")
    blocks.to_csv(out / "ext_spectral_blocks.csv", index=False, float_format="%.6f")
    net_s = pd.DataFrame(nets)
    net_r = pd.DataFrame({p: res["net"][(p, "Gate-R")].loc[start:] for p in nets})
    print("\nGate-S (blockwise Gate-R across the spectrum of M) against Gate-R, by pair:")
    print(sg.round(4).to_string(index=False))
    print("\nAverage over pairs, Gate-S minus Gate-R (joint block bootstrap):")
    print("  Sharpe:", {k: round(v, 4) for k, v in average_sharpe_diff_test(net_s, net_r).items()})
    print("  Vol:   ", {k: round(v, 4) for k, v in average_vol_diff_test(net_s, net_r).items()})
    print(f"\nSpectrum of {cfg.PRIMARY_PAIR}: mean share of D2 and V and mean delta by block:")
    print(blocks[blocks["pair"] == cfg.PRIMARY_PAIR].drop(columns="pair").round(4).to_string(index=False))

    bs = robustness.bootstrap_size_check(bt)
    bs.to_csv(out / "ext_bootstrap_size.csv", index=False, float_format="%.6f")
    print(f"\nMonte Carlo error of Gate-R delta with B = {int(bs['B'].iloc[0])} resamples, by pair:")
    print(bs.round(4).to_string(index=False))

    fc = robustness.run_full_costs(bt, res, start)
    fc.to_csv(out / "ext_full_costs.csv", index=False, float_format="%.6f")
    print("\nFuller costs, average net Sharpe by variant:")
    print(fc.drop(columns="Pair").groupby("Variant", sort=False).mean().round(4).to_string())

    rf = load_rf_series()
    if rf is None:
        print(f"\nNo {cfg.RF_SERIES_FILE.name}: time-varying risk-free check skipped.")
    else:
        tv = robustness.rf_timevarying(res, rf, start)
        tv.to_csv(out / "ext_rf_timevarying.csv", float_format="%.6f")
        print("\nTime-varying risk-free rate, average net Sharpe:")
        print(tv.round(4).to_string())
    logging.info("Extensions written to %s (%.0f s)", out, time.time() - t0)


if __name__ == "__main__":
    main()
