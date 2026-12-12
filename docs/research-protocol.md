# Research protocol

These rules keep the backtest honest and reproducible. They apply to every change that can move
a reported number.

## Non-negotiables

1. **No look-ahead.** At rebalance date *t*, every input is dated ≤ *t*: the estimation window,
   covariance, bootstrap, percentile history and vol proxies. Typical leaks are full-sample
   means and stds, `rank()` over the whole series, `shift(-k)`, `.loc[t:]`, and caches keyed without the date.
2. **Valid weights.** Weights are finite, ≥ 0 for long-only rules and sum to 1 within 1e-6. On failure,
   fall back to 1/N through `strategies._fallback` and log it. Never crash the run.
3. **One source of truth.** Every parameter lives in `config.py`.
4. **δ convention.** δ is always the weight on the aggressive portfolio.
5. **Generated outputs are never hand-edited.** `results/`, `figures/` and `data/` are regenerated.
6. **Tests pin behaviour.** A change in behaviour needs a new or adjusted test in `tests/`.

## Invariants the tests enforce

| Test | What it pins |
|---|---|
| `test_ratio_gate_bounds` | Gate-R δ ∈ [0, 1]; D² = 0 or NaN → δ = 0 |
| `test_membership.py` | Spells are start-inclusive, end-exclusive; validation flags bad, overlapping and wrong-size months; a stock is never held before it joins the index; the membership mask is in the cache key |
| `test_percentile_rank_strict` | Gate-P counts only strictly lower history (ties do not count, §3.9); empty history → 0.5 |
| `test_stationary_bootstrap_indices` | Indices in range; block continuation ≈ 1 − 1/block |
| `test_disagreement_decomposition` | Proposition 1: E[D²] = signal + V |
| `test_extensions.py` | EWMA and band never increase δ's total variation; flat cost vectors reproduce the default simulation exactly; κ = 1 is Gate-R; the risk-free rate for month m is the one known at its start |
| `test_spectral_gate.py` | Gate-S: one block is Gate-R; D² and V split exactly across blocks; the shrunk bet sums to zero and is scale invariant; noise in one direction shrinks only its block; the oracle risk is never above Gate-R's; the long-only projection is never further from a long-only target |
| `test_gmv_disagreement_equals_excess_variance` | Proposition 3(a): ‖w_GMV − w_R‖²_Σ = σ²_R − σ²_GMV |
| `test_bootstrap_size_check` | The Monte Carlo error of δ from B resamples is zero when the two halves of the resamples coincide |
| `test_scale_invariance`, `test_ratio_gate_scale_invariant` | Scaling returns by s leaves weights and δ unchanged |
| `test_truth_matches_gmv_theory` | MC truth: V = σ²_GMV (N−1)/(T−N−1), d̄ = w* − 1/N |
| `test_resampler.py` | Bayesian weights are positive, blocked and have bootstrap variance; pseudo-samples match weighted moments; at high N/T the stationary bootstrap's V̂ explodes and the Bayesian one does not |
| `test_small_run_obeys_propositions` | MC: E[D²] = S + V, oracle beats both standalone strategies, δ* flat in S3 |
| `test_s2_holds_total_variance_fixed`, `test_s3_scales_covariance` | Scenario designs do what the paper says |
| `test_variance.py` | Variance test is exact on identical series, has power, and has size ≈ 5% under the null |
| `test_trust_validation.py` | Trust validation recovers a planted δ → next-month risk link, finds none when absent, and pairs δ_t only with later returns |

## Adding a strategy

1. `strategies.py`: `def name(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray`. Use
   `_clean` / `_valid` and `_fallback` on failure.
2. Append it to `AGGRESSIVE` or `ROBUST`, then add its label to `config.STRATEGY_LABELS`.
3. Add it to the scale-invariance test, plus a weight-validity test.
4. Bump `config.CACHE_VERSION`.
5. Note that every new pair adds trials to the deflated Sharpe ratio, which lowers the significance of everything else.

## Adding a gate variant or robustness test

- Gate maths goes in `disagreement_gate.py` as a pure numpy function with no project imports.
  Add an invariant test for it (bounds, scale invariance, a known closed-form case).
- Wiring goes in `backtest.py` (main variants, `config.VARIANTS`) or `robustness.py` (side analyses).
- A new variant that gets compared with Gate-R counts as a trial for the deflated Sharpe ratio. Record it.

## Changing a reported number

1. Run `/check`, then a reduced smoke run (`/backtest-quick`), then the full `python run_backtest.py`.
2. Commit regenerated `results/` and `figures/` in a separate commit ("Regenerate results …").
3. Run `/paper-sync` so the paper drafts quote the new numbers.

## Reproducibility

- Seeds come from `config` (`BOOT_SEED`). Caches are keyed on inputs plus `CACHE_VERSION`.
- Yahoo data can be revised. The parquet cache in `data/` is the snapshot a result was produced from.
  Record its date range in the PR when numbers change.
