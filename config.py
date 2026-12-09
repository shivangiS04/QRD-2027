"""Global configuration for the disagreement-gated portfolio blending study (Nifty 50 / Nifty 100)."""
import os
from pathlib import Path

# Universe is chosen by environment variable so every module sees the same value:
#   QRD_UNIVERSE=nifty100 python run_backtest.py
# Nifty 50 keeps the original paths; Nifty 100 writes to its own sub-folders.
UNIVERSE = os.environ.get("QRD_UNIVERSE", "nifty50")
assert UNIVERSE in ("nifty50", "nifty100"), f"QRD_UNIVERSE must be nifty50 or nifty100, got {UNIVERSE!r}"
_SUB = "" if UNIVERSE == "nifty50" else UNIVERSE
# Survivorship check: QRD_BALANCED=1 keeps only stocks already trading before
# BALANCED_CUTOFF and writes to its own "balanced" sub-folders (prices are shared).
BALANCED = os.environ.get("QRD_BALANCED", "0") == "1"
BALANCED_CUTOFF = "2005-12-31"   # a full covariance window before the first rebalance date
# Survivorship fix: QRD_PIT=1 makes a stock eligible at rebalance date t only if it was an index
# member at t (spells in membership/*.csv, NSE effective dates) and writes to "pit" sub-folders.
PIT = os.environ.get("QRD_PIT", "0") == "1"

ROOT = Path(__file__).resolve().parent
if PIT:
    _SUB = str(Path(_SUB) / "pit")     # own prices too: the universe includes past members
_PRICE_DIR = ROOT / "data" / _SUB
if BALANCED:
    _SUB = str(Path(_SUB) / "balanced")
DATA_DIR = ROOT / "data" / _SUB
RESULTS_DIR = ROOT / "results" / _SUB
FIGURES_DIR = ROOT / "figures" / _SUB
for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PRICES_CACHE = _PRICE_DIR / f"{UNIVERSE}_prices.parquet"
INDEX_CACHE = ROOT / "data" / "nifty50_index.parquet"
INDIA_VIX_CACHE = ROOT / "data" / "india_vix.parquet"
WEIGHTS_CACHE = DATA_DIR / "weights_cache.pkl"
BOOT_CACHE = DATA_DIR / "bootstrap_cache.pkl"
RESULTS_PICKLE = RESULTS_DIR / "backtest_results.pkl"
MC_RESULTS_PICKLE = RESULTS_DIR / "montecarlo_results.pkl"

# ---------------------------------------------------------------------------
# Universe: current constituents from the official NSE lists (niftyindices.com,
# ind_nifty50list.csv / ind_niftynext50list.csv, downloaded 2026-11-30; yfinance ".NS").
# Nifty 100 = Nifty 50 + Nifty Next 50 (checked against ind_nifty100list.csv).
# NOTE: using *current* constituents over the full history introduces
# survivorship bias; this is a known limitation of the design.
# ---------------------------------------------------------------------------
NIFTY50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
    "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS", "ITC.NS",
    "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TMPV.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "BSE.NS",
]
assert len(NIFTY50_TICKERS) == 50

NIFTY_NEXT50_TICKERS = [
    "ABB.NS", "ADANIENSOL.NS", "ADANIGREEN.NS", "ADANIPOWER.NS", "AMBUJACEM.NS",
    "BAJAJHLDNG.NS", "BANKBARODA.NS", "BOSCHLTD.NS", "BPCL.NS", "BRITANNIA.NS",
    "CANBK.NS", "CGPOWER.NS", "CHOLAFIN.NS", "CUMMINSIND.NS", "DIVISLAB.NS",
    "DLF.NS", "DMART.NS", "ENRIN.NS", "GAIL.NS", "GODREJCP.NS",
    "HAL.NS", "HDFCAMC.NS", "HINDZINC.NS", "HYUNDAI.NS", "IDEA.NS",
    "IOC.NS", "IRFC.NS", "JINDALSTEL.NS", "LTM.NS", "MAZDOCK.NS",
    "MOTHERSON.NS", "MUTHOOTFIN.NS", "PFC.NS", "PIDILITIND.NS", "PNB.NS",
    "POLYCAB.NS", "POWERINDIA.NS", "SIEMENS.NS", "SOLARINDS.NS", "TATACAP.NS",
    "TATAPOWER.NS", "TMCV.NS", "TORNTPHARM.NS", "TVSMOTOR.NS", "UNIONBANK.NS",
    "VAML.NS", "VBL.NS", "VEDL.NS", "WIPRO.NS", "ZYDUSLIFE.NS",
]
assert len(NIFTY_NEXT50_TICKERS) == 50 and not set(NIFTY_NEXT50_TICKERS) & set(NIFTY50_TICKERS)

TICKERS = NIFTY50_TICKERS if UNIVERSE == "nifty50" else NIFTY50_TICKERS + NIFTY_NEXT50_TICKERS

# Point-in-time membership spells: one row per (ticker, start, end) with start inclusive and end
# exclusive (blank = still a member). See membership/README.md.
MEMBERSHIP_DIR = ROOT / "membership"
MEMBERSHIP_FILES = {"nifty50": ["nifty50.csv"], "nifty100": ["nifty50.csv", "niftynext50.csv"]}[UNIVERSE]
MEMBERSHIP_SIZE = {"nifty50": 50, "nifty100": 100}[UNIVERSE]
if PIT:   # download every stock that was a member at any time, not only today's members
    import csv as _csv
    for _f in MEMBERSHIP_FILES:
        if (MEMBERSHIP_DIR / _f).exists():
            with open(MEMBERSHIP_DIR / _f, newline="", encoding="utf-8") as _fh:
                TICKERS = TICKERS + [r["ticker"] for r in _csv.DictReader(_fh) if r["ticker"] not in TICKERS]

# Older Yahoo symbols used to back-fill history for renamed/demerged names.
TICKER_ALIASES = {
    "TMPV.NS": ["TATAMOTORS.NS"],
    "ETERNAL.NS": ["ZOMATO.NS"],
}
INDEX_TICKER = "^NSEI"
INDIA_VIX_TICKER = "^INDIAVIX"   # Yahoo history starts Mar-2008

# ---------------------------------------------------------------------------
# Sample / estimation
# ---------------------------------------------------------------------------
START_DATE = "2005-01-01"
END_DATE = "2026-09-30"
OOS_START = START_DATE  # §5.2: evaluation starts at the first month-end with a full COV_WINDOW;
                        # Backtest enforces the full window, so this only bounds it from below

COV_WINDOW = 252        # trading days
REBAL_FREQ = "M"        # monthly (month-end trading day)
# Minimum valid daily returns in the window for eligibility. Close to COV_WINDOW on
# purpose: the window is trimmed to rows where every eligible name has data, so a
# lower bound (was 126) let one recent listing shorten the window for all names
# (T fell to ~127 in 25% of Nifty 50 months; with N ~ 100 that makes S near-singular).
MIN_OBS = 240
FFILL_LIMIT = 5         # forward-fill prices up to 5 days
STALE_RUN = 10          # >= this many identical consecutive closes => stale data, blanked
MAX_ABS_DAILY_RET = 0.40  # |r| above this treated as a data error (set to 0)

# ---------------------------------------------------------------------------
# Gate-R (main rule): bootstrap self-disagreement
# ---------------------------------------------------------------------------
BOOT_B = 200            # bootstrap resamples per rebalance date (§5.4)
BOOT_BLOCK = 20         # mean block length (days) of the stationary bootstrap
BOOT_SEED = 2027
N_JOBS = None           # worker processes for the bootstrap (None = all cores)
BOOT_BLOCK_GRID = [10, 20, 40]   # Gate-R block-length sensitivity (days)

# ---------------------------------------------------------------------------
# Gate-P (benchmark): percentile of raw disagreement
# ---------------------------------------------------------------------------
DELTA_MAX = 0.6
LOOKBACK_H = 36         # months of D history for percentile rank
STATIC_DELTA = 0.5      # fixed 50/50 blend

DELTA_MAX_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]
LOOKBACK_GRID = [12, 24, 36, 48, 60]

# ---------------------------------------------------------------------------
# Costs and risk-free
# ---------------------------------------------------------------------------
STT = 0.001             # 0.1% each side (delivery)
STAMP_DUTY_BUY = 0.00015
BROKERAGE = 0.0003      # per side
TC_ROUNDTRIP = 2 * STT + STAMP_DUTY_BUY + 2 * BROKERAGE   # = 0.275%

RF_ANNUAL = 0.065
RF_MONTHLY = (1 + RF_ANNUAL) ** (1 / 12) - 1
RF_DAILY = (1 + RF_ANNUAL) ** (1 / 252) - 1

CER_GAMMA = 5.0          # risk aversion for the certainty-equivalent return (annualised)
COST_GRID = (0.0, TC_ROUNDTRIP, 0.005)   # round-trip costs for the cost-sensitivity table
RF_GRID = (0.04, RF_ANNUAL, 0.08)        # annual risk-free rates for the ranking check

# ---------------------------------------------------------------------------
# Robustness extensions (run_extensions.py). The main specification above is unchanged;
# every grid here was fixed before any extension result was computed.
# ---------------------------------------------------------------------------
DELTA_EWMA_GRID = [0.5, 0.75]      # turnover-aware Gate-R: weight on last month's smoothed δ
DELTA_BAND_GRID = [0.05, 0.10]     # no-trade band: δ changes only when the target moves more than this
V_SCALE_GRID = [1.0, 1.25]         # Gate-R with V scaled by κ; 1.25 offsets the ~20% simulated bias of V-hat

# Fuller Indian equity-delivery costs per side (fractions of traded value), schedule from Oct 2024,
# applied to the whole sample. Brokerage, exchange and SEBI charges attract GST.
EXCHANGE_TXN = 0.0000297           # NSE transaction charge, equity cash segment
SEBI_FEE = 0.000001                # ₹10 per crore
GST_RATE = 0.18
_FEES = BROKERAGE + EXCHANGE_TXN + SEBI_FEE
COST_BUY_FULL = STT + STAMP_DUTY_BUY + _FEES * (1 + GST_RATE)    # ≈ 0.154%
COST_SELL_FULL = STT + _FEES * (1 + GST_RATE)                    # ≈ 0.139%
IMPACT_NEXT50_GRID = [0.0, 0.001, 0.0025]   # extra cost per side on Nifty Next 50 names (impact proxy)

# Optional time-varying risk-free rate: CSV with columns date, rate (annual, in %), e.g. the RBI
# 91-day T-bill cut-off yield. Downloaded by hand; the pipeline never fetches it.
RF_SERIES_FILE = ROOT / "data" / "rf_india_91d.csv"

# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
SUBPERIODS = {
    "2008-2009": ("2008-01-01", "2009-12-31"),
    "2014-2019": ("2014-01-01", "2019-12-31"),
    "2020-2026": ("2020-01-01", "2026-09-30"),
}
HIGH_VOL_THRESHOLD = 0.25  # annualised 21-day vol for shading in Figure 1
# Matched = constant δ equal to Gate-R's mean δ (hindsight diagnostic, not investable).
# Tu-Zhou = plug-in δ = D²/(D² + V), the Tu–Zhou (2011) formula without Gate-R's bias correction.
VARIANTS = ["Aggressive", "Robust", "Static", "Gate-P", "Gate-R", "Tu-Zhou", "Matched"]
MAIN_VARIANT = "Gate-R"
PRIMARY_PAIR = "MinVar vs EW"

STRATEGY_LABELS = {
    "min_variance": "MinVar",
    "max_sharpe": "MaxSharpe",
    "hrp": "HRP",
    "inverse_vol": "InvVol",
    "ledoit_wolf_minvar": "LW-MinVar",
    "equal_weight": "EW",
    "erc": "ERC",
}

CACHE_VERSION = "v4"

# ---------------------------------------------------------------------------
# Bootstrap confidence intervals on reported tables (monthly series)
# ---------------------------------------------------------------------------
CI_LEVEL = 0.95
CI_B = 1000             # resamples
CI_BLOCK_MONTHS = 6     # mean block length, months (distinct from BOOT_BLOCK, which is in days)

# Ledoit & Wolf (2008, Section 3.2.2) studentized circular block bootstrap for Sharpe
# differences, and the joint test of the average Sharpe gap across pairs.
SR_BOOT_M = 4999                 # bootstrap resamples per test
SR_BOOT_BLOCK = 5                # circular block size, months (main specification)
SR_BOOT_BLOCK_GRID = [3, 5, 8]   # block sizes reported as a sensitivity check
SR_BOOT_SEED = 2027

# Trust validation: does δ_t forecast the optimiser's realised risk advantage next month?
TRUST_NW_LAGS = 6                # Newey-West lags (months) for the per-pair slope t-statistic

# ---------------------------------------------------------------------------
# Monte Carlo (paper Section 4, Appendix C): unconstrained GMV vs 1/N
# ---------------------------------------------------------------------------
MC_T = COV_WINDOW                 # window length; c = N / MC_T
MC_N_GRID = [25, 50, 100, 150]    # c ≈ 0.10, 0.20, 0.40, 0.60
MC_SCENARIOS = ["S1", "S2", "S3"] # static / changing signal / changing volatility
MC_PATHS = 500                    # independent paths per scenario and N (~12 h run)
MC_MONTHS = 200                   # windows per path (one full sine cycle in S2, S3)
MC_STATES = 9                     # sine wave discretised to this many parameter states
MC_TRUTH_REPS = 5000              # fresh windows per state for the true d̄, S, V
MC_BOOT_B = BOOT_B
MC_SEED = 2027
MC_S2_DISPERSION = (0.5, 1.5)     # S2: β dispersion multiplier range (total variance held fixed)
MC_S3_SCALE = (0.5, 2.0)          # S3: return-scale multiplier range
MC_MIN_IDIO_SHARE = 0.05          # S2 floor: idiosyncratic variance ≥ this share of total
# Table D: constraint check. Independent S1 windows, unconstrained GMV and long-only
# min-variance (the backtest's optimiser) vs 1/N; adds the Tu–Zhou plug-in rule.
MC_D_WINDOWS = 120                # independent windows per (optimiser, N)
MC_D_BOOT_B = 100                 # bootstrap resamples per window (long-only solves are slow)
MC_D_TRUTH_REPS = 1000            # fresh windows for the true d̄, S, V
MC_D_CHUNK = 10                   # windows per worker job
# Table E: resampler check. Same design as Table D for each resampling method: the stationary
# bootstrap (main) and the block Bayesian bootstrap, which keeps every day with a positive
# weight so resampled covariances never lose rank (remedy for unconstrained GMV at high N/T).
MC_E_METHODS = ["stationary", "bayesian"]
# V-hat is biased down by ~20% for the long-only rule in simulation (Table D); κ = 1/(1 − 0.2)
# rescales it. Reported as a sensitivity (simulation-calibrated, never fitted on the backtest).
V_SCALE_KAPPA = 1.25
