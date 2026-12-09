"""Figures for the paper (static matplotlib, saved as PDF + PNG)."""
from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import config as cfg  # noqa: E402
from disagreement_gate import tu_zhou_plugin  # noqa: E402
from metrics import sharpe_ratio  # noqa: E402

# Validated categorical palette (fixed order) and neutral inks.
SERIES = {"Aggressive": "#257de0", "Robust": "#f47230", "Static": "#00b894",
          "Gate-P": "#9aa0a6", "Gate-R": "#6a4ce2", "Tu-Zhou": "#c2185b", "Matched": "#d4a017"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHADE = "#efefef"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "semibold",
})


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(cfg.FIGURES_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _high_vol_spans(vix: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    flag = (vix > cfg.HIGH_VOL_THRESHOLD).astype(int)
    spans, start = [], None
    for t, f in flag.items():
        if f and start is None:
            start = t
        elif not f and start is not None:
            spans.append((start, t))
            start = None
    if start is not None:
        spans.append((start, flag.index[-1]))
    return spans


def figure1(res: dict, pair: str = cfg.PRIMARY_PAIR) -> None:
    """Top: cross- vs self-disagreement (annualised TE). Bottom: δ of Gate-R and Gate-P."""
    gr = res["gate_r"][pair].loc[cfg.OOS_START:]
    gp = res["gate"][pair]["delta"].reindex(gr.index)
    vix = res["robustness"]["vol_proxy"]["vol_daily"]["vix_proxy"].loc[cfg.OOS_START:]
    spans = _high_vol_spans(vix)
    ann = lambda x: np.sqrt(x.astype(float).clip(lower=0) * 252)  # noqa: E731
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax in axes:
        for a, b in spans:
            ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
    axes[0].plot(gr.index, ann(gr["D2"]), color=SERIES["Aggressive"], lw=1.6, label="cross-disagreement √D²")
    axes[0].plot(gr.index, ann(gr["V"]), color=SERIES["Robust"], lw=1.6, label="self-disagreement √V")
    axes[0].set_ylabel("tracking error (ann.)")
    axes[0].legend(loc="upper right")
    axes[1].plot(gr.index, gr["delta"], color=SERIES["Gate-R"], lw=1.8, label="Gate-R  δ = max(0, 1 − V/D²)")
    axes[1].plot(gp.index, gp.values, color=SERIES["Gate-P"], lw=1.2, label="Gate-P  δ = δmax(1 − pct)")
    axes[1].axhline(cfg.STATIC_DELTA, color=INK2, lw=0.8, ls="--")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_ylabel("δ (weight on aggressive)")
    axes[1].legend(loc="upper right")
    axes[0].set_title(f"Disagreement gates — {pair} (Nifty {cfg.UNIVERSE[5:]}). Shaded: 21-day vol > "
                      f"{cfg.HIGH_VOL_THRESHOLD:.0%} ann.", loc="left")
    _save(fig, "figure1_disagreement_timeseries")


def figure2(res: dict, pair: str = cfg.PRIMARY_PAIR) -> None:
    start = max(res["net"][(pair, v)].index[0] for v in cfg.VARIANTS)   # common period (§5.2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ends = {}
    for v in cfg.VARIANTS:
        net = res["net"][(pair, v)].loc[start:]
        wealth = (1 + net).cumprod()
        wealth = pd.concat([pd.Series([1.0], index=[net.index[0] - pd.offsets.MonthEnd(1)]), wealth])
        ax.plot(wealth.index, wealth.values, color=SERIES[v], lw=2 if v == cfg.MAIN_VARIANT else 1.4,
                label=f"{v} (net SR {sharpe_ratio(net):.2f})")
        ends[v] = (wealth.index[-1], np.log10(wealth.values[-1]))
    # De-collide end labels (min spacing in log10 units), then place them.
    order = sorted(ends, key=lambda k: ends[k][1])
    ys, gap = [], 0.07
    for k in order:
        y = ends[k][1]
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for k, y in zip(order, ys):
        ax.annotate(k, (ends[k][0], 10 ** y), xytext=(4, 0), textcoords="offset points",
                    color=INK, fontsize=8, va="center", annotation_clip=False)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of ₹1 (log, net of costs)")
    ax.set_title(f"Cumulative net returns — {pair}, from {start:%b %Y}", loc="left")
    ax.legend(loc="upper left")
    _save(fig, "figure2_cumulative_returns")


def figure3(res: dict) -> None:
    pairs = list(res["gate"].keys())
    start = max(s.index[0] for s in res["net"].values())   # common period (§5.2)
    M = pd.DataFrame({v: [sharpe_ratio(res["net"][(p, v)].loc[start:]) for p in pairs]
                      for v in cfg.VARIANTS}, index=pairs)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(M.values, cmap=cmap, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(M.columns)), M.columns)
    ax.set_yticks(range(len(M.index)), M.index)
    mid = (np.nanmin(M.values) + np.nanmax(M.values)) / 2
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            val = M.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if val > mid else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("Net Sharpe ratio (ann.)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"Net Sharpe ratio from {start:%b %Y}: {len(pairs)} pairs × {len(cfg.VARIANTS)} variants",
                 loc="left")
    _save(fig, "figure3_sharpe_heatmap")


def figure_delta_distribution(res: dict) -> None:
    """Histogram of Gate-R delta pooled across all pairs, this universe; a second
    panel adds the other universe's own backtest_results.pkl if it already exists
    (never triggers a rerun)."""
    own = pd.concat([g["delta"] for g in res["gate_r"].values()]).dropna()
    other_label = "nifty100" if cfg.UNIVERSE == "nifty50" else "nifty50"
    other_sub = other_label if other_label == "nifty100" else ""   # mirrors config.py's _SUB
    other_pickle = cfg.ROOT / "results" / other_sub / "backtest_results.pkl"
    other = None
    if other_pickle.exists():
        with open(other_pickle, "rb") as f:
            other_res = pickle.load(f)
        other = pd.concat([g["delta"] for g in other_res["gate_r"].values()]).dropna()

    n_panels = 2 if other is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, vals, label in zip(axes, [own, other], [cfg.UNIVERSE, other_label]):
        if vals is None:
            continue
        ax.hist(vals.values, bins=30, range=(0, 1), color=SERIES["Gate-R"], alpha=0.85,
               edgecolor="white", linewidth=0.3)
        ax.set_xlabel("Gate-R δ (weight on aggressive)")
        ax.set_title(f"{label}: {len(vals)} pair-months, mean {vals.mean():.2f}", loc="left")
    axes[0].set_ylabel("Count")
    _save(fig, "figure7_delta_hist")


def figure_trust_by_pair(res: dict) -> None:
    """Rule-specific trust: mean Gate-R δ per pair with its 10–90% range over months,
    against the uncorrected Tu–Zhou plug-in (always at or above Gate-R)."""
    rows = []
    for pair, g in res["gate_r"].items():
        d = g["delta"].astype(float)
        tz = [tu_zhou_plugin(a, b) for a, b in zip(g["D2"].astype(float), g["V"].astype(float))]
        rows.append((pair, d.mean(), d.quantile(0.1), d.quantile(0.9), float(np.mean(tz))))
    df = pd.DataFrame(rows, columns=["pair", "mean", "q10", "q90", "tz"]).sort_values("mean")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(df) + 1.2))
    ax.hlines(y, df["q10"], df["q90"], color=SERIES["Gate-R"], lw=2, alpha=0.45,
              label="Gate-R, 10–90% of months")
    ax.plot(df["mean"], y, "o", ms=8, color=SERIES["Gate-R"], mec="white", mew=1.5,
            label="Gate-R, mean δ")
    ax.plot(df["tz"], y, "D", ms=7, mfc="white", mec=SERIES["Tu-Zhou"], mew=2,
            label="Tu–Zhou plug-in, mean δ")
    ax.axvline(cfg.STATIC_DELTA, color=INK2, lw=0.8, ls="--")
    ax.text(cfg.STATIC_DELTA, len(df) - 0.4, " Static", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(y, df["pair"])
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.6, len(df) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("δ (weight on the optimised portfolio)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 0.3 / len(df)), ncol=3, fontsize=8)
    ax.set_title(f"How much Gate-R trusts each optimiser — Nifty {cfg.UNIVERSE[5:]}", loc="left")
    _save(fig, "figure8_trust_by_pair")


def main(res: dict | None = None) -> None:
    if res is None:
        with open(cfg.RESULTS_PICKLE, "rb") as f:
            res = pickle.load(f)
    figure1(res)
    figure2(res)
    figure3(res)
    figure_delta_distribution(res)
    figure_trust_by_pair(res)


if __name__ == "__main__":
    main()
