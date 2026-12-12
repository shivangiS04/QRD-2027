# QRD-2027: Disagreement-Gated Portfolio Blending

Backtest code for the paper *Disagreement-Gated Portfolio Blending* (Nifty 50 and Nifty 100, 2008–2026).

Each month we hold `w = δ·w_A + (1-δ)·w_R`, a blend of an optimised ("aggressive") portfolio `w_A`
and a naive ("robust") one `w_R`. The blend weight δ comes from how much the two disagree compared with
how much the optimiser disagrees with *itself* under bootstrap resampling:

- cross-disagreement `D² = d'Md`, with `d = w_A − w_R` and `M` the Ledoit–Wolf covariance
- self-disagreement `V` = bootstrap variance of `d` measured in the same metric
- **Gate-R:** `δ = max(0, 1 − V/D²)`. Trust the optimiser only as far as its bet exceeds its own noise.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.12 (pinned versions used for the paper)
python -m pytest -q                      # unit tests, synthetic data, ~15 s
python run_backtest.py                   # full run: downloads data, ~minutes first time, then cached
QRD_UNIVERSE=nifty100 python run_backtest.py   # same for Nifty 100 -> results/nifty100/, figures/nifty100/
```

## Results

Evaluation runs monthly from Feb 2006 (248 months). Gate-P needs 36 months of disagreement
history, so every comparison that includes it uses the common period, Feb 2009 – Sep 2026
(212 months). Net Sharpe for MinVar vs EW on that period:

| Universe | Aggressive | Robust | Static 0.5 | Gate-P | Gate-R | Tu-Zhou | Matched |
|---|---|---|---|---|---|---|---|
| Nifty 100 | 1.146 | 0.947 | 1.079 | 1.024 | 1.144 | 1.144 | 1.142 |
| Nifty 50 | 0.951 | 0.938 | 0.979 | 0.958 | 0.974 | 0.971 | 0.968 |

Tu-Zhou is the plug-in weight D²/(D² + V), the Tu–Zhou (2011) formula without Gate-R's bias correction.

Full tables: `results/table1b_common_period.csv` (Nifty 50) and `results/nifty100/table1b_common_period.csv`.
Figures: `figures/` and `figures/nifty100/`. Monte Carlo tables A–D: `results/table[ABCD]*.csv`.
Variance tests (Gate-R vs every variant; the loss the gate targets is a variance loss):
`table18_variance_tests.csv`, `table18b_average_vol_gap.csv`. Does δ forecast the optimiser's
next-month risk advantage? `table19_trust_validation.csv`. Trust by pair: `figure8_trust_by_pair`.
All are rebuilt from the saved pickle by `generate_tables.py` / `generate_figures.py`.
Survivorship check (stocks already trading by Dec 2005): `results/balanced/` and `results/nifty100/balanced/`.
Caveats (survivorship bias, constant 6.5% risk-free rate, no point-in-time membership) are listed in
the paper's data section.

`gate_r/` holds an independent second implementation used to cross-check the main results
(see [gate_r/README_RUN.md](gate_r/README_RUN.md)).

## Reproducing the results

```bash
pip install -r requirements.txt
python run_backtest.py                         # Nifty 50, ~25 min on 8 cores
QRD_UNIVERSE=nifty100 python run_backtest.py   # Nifty 100, ~75 min
QRD_PIT=1 python run_backtest.py               # point-in-time membership -> results/pit/ (see membership/README.md)
python montecarlo.py                           # paper §4, ~12 h at MC_PATHS=500 (config.py)
python montecarlo.py --constraint-check        # table D: long-only vs unconstrained, ~20 min
python montecarlo.py --resampler-check         # table E: stationary vs block Bayesian bootstrap, ~40 min
python montecarlo.py --spectral-check          # table F: Gate-S (blockwise Gate-R) vs Gate-R with known truth
QRD_BALANCED=1 python run_backtest.py          # survivorship check -> results/balanced/
python run_block_sensitivity.py                # Gate-R block lengths 10/20/40 days -> table15 (slow)
QRD_UNIVERSE=nifty100 python run_block_sensitivity.py
python run_extensions.py                       # turnover-aware Gate-R, κ-scaled V, Gate-S, B-resample error, fuller costs, time-varying rf
QRD_UNIVERSE=nifty100 python run_extensions.py
pytest tests/                                  # unit + integration tests, synthetic data, ~20 s
```

Time-varying risk-free rate (optional): save the RBI 91-day T-bill cut-off yield (RBI DBIE) or an
equivalent monthly series as `data/rf_india_91d.csv` with columns `date,rate` (annual %). Each month
uses the last rate published before it starts. Without the file that check is skipped.

First run downloads prices from Yahoo into `data/` (git-ignored) and caches weights and
bootstrap resamples; delete the cache only when its inputs change (see [docs/architecture.md](docs/architecture.md)).

Outputs: tables in `results/` (`results/nifty100/` for the second universe), figures in
`figures/` (`figures/nifty100/`), Monte Carlo tables A–C in `results/`. To rebuild tables and
figures from the saved pickle without re-running the backtest or Monte Carlo:
```bash
python generate_tables.py
QRD_UNIVERSE=nifty100 python generate_tables.py
python generate_figures.py
QRD_UNIVERSE=nifty100 python generate_figures.py
```

## Repository layout

| Path | Contents |
|---|---|
| `config.py` | All parameters (dates, windows, costs, gate settings). Change things here. |
| `data_loader.py`, `strategies.py`, `disagreement_gate.py`, `backtest.py` | Data, weighting rules, gate, simulation |
| `robustness.py`, `metrics.py` | Sensitivity tests, Sharpe tests, deflated Sharpe |
| `generate_tables.py`, `generate_figures.py` | Paper tables and figures |
| `tests/` | Invariants of the gate maths |
| `docs/` | Architecture, research protocol, development workflow |

## Documentation

Start at [docs/README.md](docs/README.md).

## Contributing

Branch from `main` as `feature/<topic>` or `fix/<topic>`, run the tests, and open a PR for review.
Rules that every change must keep: no look-ahead, valid long-only weights, constants only in
`config.py`, and a test for every behaviour change. See [docs/research-protocol.md](docs/research-protocol.md).

## License

Code is released under the MIT License; see [LICENSE](LICENSE). Index prices are downloaded
from Yahoo Finance at run time and are not redistributed here.
