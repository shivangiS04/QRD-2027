"""Download, clean and cache Nifty 50 / Nifty 100 price data from Yahoo Finance."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config as cfg

log = logging.getLogger(__name__)


def _yf_download(tickers, start, end) -> pd.DataFrame:
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers, start=start, end=end_excl, auto_adjust=True,
        progress=False, group_by="column", threads=True,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers if isinstance(tickers, str) else tickers[0])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


def _splice(primary: pd.Series, alias: pd.Series) -> pd.Series:
    """Back-fill `primary` with earlier `alias` history, chain-linked at the first overlap."""
    primary, alias = primary.dropna(), alias.dropna()
    if alias.empty:
        return primary
    if primary.empty:
        return alias
    overlap = primary.index.intersection(alias.index)
    if len(overlap) == 0:
        return primary
    d0 = overlap[0]
    earlier = alias.loc[: d0].iloc[:-1] * (primary.loc[d0] / alias.loc[d0])
    return pd.concat([earlier, primary.loc[d0:]]).sort_index()


def download_prices(tickers=None, start=cfg.START_DATE, end=cfg.END_DATE) -> pd.DataFrame:
    tickers = list(tickers or cfg.TICKERS)
    log.info("Downloading %d tickers from Yahoo Finance...", len(tickers))
    prices = _yf_download(tickers, start, end)

    # Retry tickers that came back empty, one by one.
    missing = [t for t in tickers if t not in prices or prices[t].notna().sum() == 0]
    for t in missing:
        try:
            s = _yf_download([t], start, end)
            if not s.empty:
                prices[t] = s.iloc[:, 0]
        except Exception as exc:  # noqa: BLE001
            log.warning("Retry failed for %s: %s", t, exc)

    # Back-fill renamed / demerged names from their older Yahoo symbol.
    for t, aliases in cfg.TICKER_ALIASES.items():
        for a in aliases:
            try:
                s = _yf_download([a], start, end)
            except Exception:  # noqa: BLE001
                continue
            if s.empty:
                continue
            base = prices[t] if t in prices else pd.Series(dtype=float)
            if s.iloc[:, 0].first_valid_index() is not None and (
                base.first_valid_index() is None
                or s.iloc[:, 0].first_valid_index() < base.first_valid_index()
            ):
                log.info("Splicing history of %s into %s", a, t)
                prices[t] = _splice(base, s.iloc[:, 0]).reindex(prices.index.union(s.index))
    return prices.sort_index()


def blank_stale_prices(prices: pd.DataFrame, max_run: int = cfg.STALE_RUN) -> pd.DataFrame:
    """Set to NaN the repeats in any run of >= max_run identical consecutive closes.

    Yahoo occasionally serves a frozen price for years (e.g. NESTLEIND.NS 2005-2009),
    which would masquerade as a zero-variance asset in minimum-variance optimisers.
    """
    out = prices.copy()
    for c in out.columns:
        s = out[c]
        valid = s.dropna()
        same = valid.eq(valid.shift())
        run_id = (~same).cumsum()
        run_len = same.groupby(run_id).transform("sum")
        stale = same & (run_len >= max_run)
        if stale.any():
            log.warning("%s: blanking %d stale prices (runs of >= %d identical closes)",
                        c, int(stale.sum()), max_run)
            out.loc[stale[stale].index, c] = np.nan
    return out


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Blank stale runs, forward-fill gaps of up to FFILL_LIMIT days, then drop
    tickers with too little data."""
    prices = prices.sort_index()
    prices = prices.dropna(how="all")
    prices = blank_stale_prices(prices)
    prices = prices.ffill(limit=cfg.FFILL_LIMIT)
    keep = [c for c in prices.columns if prices[c].notna().sum() >= cfg.MIN_OBS]
    dropped = sorted(set(prices.columns) - set(keep))
    if dropped:
        log.warning("Dropping tickers with < %d observations: %s", cfg.MIN_OBS, dropped)
    return prices[keep].dropna(how="all")


def load_prices(force_download: bool = False) -> pd.DataFrame:
    """Return cleaned daily adjusted close prices (date index, ticker columns)."""
    prices = pd.read_parquet(cfg.PRICES_CACHE) if cfg.PRICES_CACHE.exists() and not force_download else None
    if prices is not None and set(prices.columns) != set(cfg.TICKERS):
        log.warning("Price cache tickers differ from config.TICKERS; re-downloading.")
        prices = None
    if prices is None:
        prices = download_prices()
        if prices.empty:
            raise RuntimeError("Price download returned no data.")
        prices.to_parquet(cfg.PRICES_CACHE)
    prices = clean_prices(prices.loc[cfg.START_DATE: cfg.END_DATE])
    if cfg.BALANCED:
        keep = prices.loc[:cfg.BALANCED_CUTOFF].notna().any()
        log.info("Balanced panel: keeping %d of %d tickers trading by %s",
                 int(keep.sum()), len(keep), cfg.BALANCED_CUTOFF)
        prices = prices.loc[:, keep]
    return prices


def load_index(force_download: bool = False) -> pd.Series:
    """Nifty 50 index level (^NSEI). Falls back to None if unavailable."""
    if cfg.INDEX_CACHE.exists() and not force_download:
        s = pd.read_parquet(cfg.INDEX_CACHE).iloc[:, 0]
    else:
        try:
            df = _yf_download([cfg.INDEX_TICKER], cfg.START_DATE, cfg.END_DATE)
        except Exception as exc:  # noqa: BLE001
            log.warning("Index download failed: %s", exc)
            return None
        if df.empty:
            return None
        df.columns = ["NIFTY50"]
        df.to_parquet(cfg.INDEX_CACHE)
        s = df.iloc[:, 0]
    return s.loc[cfg.START_DATE: cfg.END_DATE].ffill(limit=cfg.FFILL_LIMIT).dropna()


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns; implausible moves (|r| > MAX_ABS_DAILY_RET) set to 0."""
    rets = prices.pct_change(fill_method=None).iloc[1:]
    bad = rets.abs() > cfg.MAX_ABS_DAILY_RET
    n_bad = int(bad.values.sum())
    if n_bad:
        log.warning("Zeroing %d implausible daily returns (|r| > %.0f%%)",
                    n_bad, 100 * cfg.MAX_ABS_DAILY_RET)
        rets = rets.mask(bad, 0.0)
    return rets.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Point-in-time index membership (QRD_PIT=1)
# ---------------------------------------------------------------------------
def load_membership(files=None, directory=None) -> pd.DataFrame:
    """Membership spells (ticker, start, end, index) for the configured universe.

    start is inclusive and end exclusive (NSE effective dates); a blank end means the stock
    is still a member. Raises if no spells are found, so a PIT run cannot silently fall back
    to today's members.
    """
    directory = cfg.MEMBERSHIP_DIR if directory is None else directory
    frames = []
    for f in (cfg.MEMBERSHIP_FILES if files is None else files):
        path = directory / f
        if path.exists():
            df = pd.read_csv(path, parse_dates=["start", "end"], dtype={"ticker": str})
            frames.append(df.assign(index=path.stem))
    spells = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if spells.empty:
        raise RuntimeError(f"No membership spells in {directory}; see membership/README.md.")
    return spells[["ticker", "start", "end", "index"]]


def membership_mask(spells: pd.DataFrame, dates, tickers) -> pd.DataFrame:
    """Boolean dates x tickers: True where some spell has start <= date < end."""
    dates = pd.DatetimeIndex(dates)
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for row in spells.itertuples(index=False):
        if row.ticker in mask.columns:
            end = row.end if pd.notna(row.end) else dates.max() + pd.Timedelta(days=1)
            mask.loc[(dates >= row.start) & (dates < end), row.ticker] = True
    return mask


def validate_membership(spells: pd.DataFrame, dates, expected: int, prices: pd.DataFrame | None = None) -> dict:
    """Checks a membership file before it is used. Returns a dict of problems and coverage.

    - bad_spells: end not after start
    - overlaps: two spells of the same ticker in the same index that overlap
    - wrong_size: month-ends (from the first spell on) where the member count != expected
    - coverage: share of member-days with a price, if `prices` is given (delisted names
      missing from Yahoo lower it; report it with the results)
    """
    bad = spells[spells["end"].notna() & (spells["end"] <= spells["start"])]
    overlaps = []
    for (idx, tic), g in spells.sort_values("start").groupby(["index", "ticker"]):
        prev_end = g["end"].iloc[:-1].tolist()          # an open spell (NaT) overlaps any later one
        if any(pd.isna(e) or s < e for s, e in zip(g["start"].iloc[1:], prev_end)):
            overlaps.append(f"{idx}:{tic}")
    dates = pd.DatetimeIndex(dates)
    month_ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    month_ends = month_ends[month_ends >= spells["start"].min()]
    tickers = sorted(spells["ticker"].unique())
    counts = membership_mask(spells, month_ends.values, tickers).sum(axis=1)
    out = {"bad_spells": bad, "overlaps": overlaps, "wrong_size": counts[counts != expected]}
    if prices is not None:
        mask = membership_mask(spells, prices.index, tickers)
        have = prices.reindex(columns=tickers).notna()
        out["coverage"] = float((mask & have).values.sum() / max(mask.values.sum(), 1))
    return out


def load_india_vix(force_download: bool = False) -> pd.Series | None:
    """India VIX daily close (^INDIAVIX; Yahoo history starts Mar-2008). None if unavailable."""
    if cfg.INDIA_VIX_CACHE.exists() and not force_download:
        s = pd.read_parquet(cfg.INDIA_VIX_CACHE).iloc[:, 0]
    else:
        try:
            df = _yf_download([cfg.INDIA_VIX_TICKER], cfg.START_DATE, cfg.END_DATE)
        except Exception as exc:  # noqa: BLE001
            log.warning("India VIX download failed: %s", exc)
            return None
        if df.empty:
            return None
        df.columns = ["INDIAVIX"]
        df.to_parquet(cfg.INDIA_VIX_CACHE)
        s = df.iloc[:, 0]
    return s.loc[cfg.START_DATE: cfg.END_DATE].dropna()


def load_rf_series(path=cfg.RF_SERIES_FILE) -> pd.Series | None:
    """Monthly risk-free rate for each return month, as a monthly simple rate.

    Reads a local CSV (date, rate in annual %), e.g. the RBI 91-day T-bill yield. The rate
    for month m is the last observation dated on or before the end of month m−1, i.e. the
    rate known when the month's position is taken. Index: monthly periods. None if absent.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["rate"]).sort_values("date")
    annual = df.set_index("date")["rate"].astype(float) / 100.0
    by_month = annual.groupby(annual.index.to_period("M")).last()
    # one month past the last print, so the last known rate also covers the month after it
    by_month = by_month.reindex(pd.period_range(by_month.index[0], by_month.index[-1] + 1, freq="M")).ffill()
    known = by_month.shift(1).dropna()   # rate known at the start of each month
    return (1 + known) ** (1 / 12) - 1
