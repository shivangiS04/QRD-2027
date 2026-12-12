"""Invariants of Gate-S, the blockwise ratio gate across the spectrum of M (synthetic data)."""
import numpy as np
import pytest

import montecarlo as mc
from disagreement_gate import dyadic_blocks, ratio_gate, self_disagreement, spectral_gate
from strategies import project_long_only


def _factor_cov(n, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, n)
    return 1e-4 * np.outer(beta, beta) + np.diag(rng.uniform(1e-4, 6e-4, n))


def _bets(n=20, B=300, seed=1):
    """A zero-sum active bet and noisy zero-sum bootstrap copies of it."""
    rng = np.random.default_rng(seed)
    d = rng.normal(0, 0.05, n)
    d -= d.mean()
    boot = d + rng.normal(0, 0.02, (B, n))
    return d, boot - boot.mean(axis=1, keepdims=True), _factor_cov(n)


def _directions(M):
    """Eigenvectors of M on zero-sum bets, by decreasing eigenvalue (as in spectral_gate)."""
    n = len(M)
    C = np.eye(n) - 1.0 / n
    lam, U = np.linalg.eigh(C @ M @ C)
    keep = np.argsort(lam)[::-1][: n - 1]
    return lam[keep], U[:, keep]


def test_dyadic_blocks_cover_every_direction_once():
    for n in (1, 2, 24, 49, 99):
        blocks = dyadic_blocks(n)
        assert np.concatenate([np.arange(n)[b] for b in blocks]).tolist() == list(range(n))
    assert [b.stop - b.start for b in dyadic_blocks(49)] == [1, 2, 4, 8, 16, 18]


def test_one_block_is_gate_r():
    d, boot, M = _bets()
    shrunk, table = spectral_gate(d, boot, M, blocks=lambda m: [slice(0, m)])
    delta = ratio_gate(float(d @ M @ d), self_disagreement(boot, M))
    assert 0 < delta < 1
    np.testing.assert_allclose(shrunk, delta * d, atol=1e-12)
    np.testing.assert_allclose(table, [[d @ M @ d, self_disagreement(boot, M), delta]], rtol=1e-9)


def test_blocks_add_up_to_d2_and_v():
    """D² and V split exactly across blocks, so Proposition 1 holds block by block."""
    d, boot, M = _bets()
    shrunk, table = spectral_gate(d, boot, M)
    assert table[:, 0].sum() == pytest.approx(d @ M @ d, rel=1e-9)
    assert table[:, 1].sum() == pytest.approx(self_disagreement(boot, M), rel=1e-9)
    assert ((table[:, 2] >= 0) & (table[:, 2] <= 1)).all()
    assert abs(shrunk.sum()) < 1e-12              # still a zero-sum bet: the blend stays fully invested


def test_spectral_gate_scale_invariant():
    d, boot, M = _bets()
    a, ta = spectral_gate(d, boot, M)
    b, tb = spectral_gate(d, boot, 9.0 * M)       # returns scaled by 3
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(ta[:, 2], tb[:, 2], atol=1e-12)


def test_noise_in_one_direction_shrinks_only_its_block():
    n = 20
    M = _factor_cov(n)
    lam, U = _directions(M)
    d = U @ np.ones(n - 1)                        # a_k = 1 in every direction
    z = np.random.default_rng(2).standard_normal(400)
    z = (z - z.mean()) / z.std()                  # bootstrap variance of u_5'd_b is exactly 0.25
    boot = d + 0.5 * np.outer(z, U[:, 5])
    shrunk, table = spectral_gate(d, boot, M)
    blocks = dyadic_blocks(n - 1)
    noisy = next(i for i, b in enumerate(blocks) if b.start <= 5 < b.stop)
    expected = 1.0 - 0.25 * lam[5] / lam[blocks[noisy]].sum()
    for i, b in enumerate(blocks):
        want = expected if i == noisy else 1.0
        assert table[i, 2] == pytest.approx(want, abs=1e-9)
        np.testing.assert_allclose(U[:, b].T @ shrunk, want, atol=1e-9)


def test_oracle_risk_never_above_gate_r():
    """S V/(S+V) is superadditive: splitting into blocks can only lower the oracle risk."""
    rng = np.random.default_rng(3)
    risk = lambda s, v: s * v / (s + v)           # noqa: E731
    for _ in range(200):
        s, v = rng.uniform(0.01, 1, 6), rng.uniform(0.01, 1, 6)
        assert risk(s, v).sum() <= risk(s.sum(), v.sum()) + 1e-12
    s = rng.uniform(0.01, 1, 6)
    assert risk(s, 0.3 * s).sum() == pytest.approx(risk(s.sum(), 0.3 * s.sum()))   # equal S_g/V_g


def test_project_long_only():
    n = 12
    M = _factor_cov(n)
    rng = np.random.default_rng(4)
    inside = rng.dirichlet(np.ones(n))
    np.testing.assert_allclose(project_long_only(inside, M), inside, atol=1e-8)    # already long-only
    w = inside + rng.normal(0, 0.15, n)
    w += (1 - w.sum()) / n
    assert w.min() < 0
    p = project_long_only(w, M)
    assert p.min() >= 0 and p.sum() == pytest.approx(1.0, abs=1e-8)
    dist = lambda x, y: float((x - y) @ M @ (x - y))   # noqa: E731
    for _ in range(50):                           # never further from a long-only target than w
        target = rng.dirichlet(np.ones(n))
        assert dist(p, target) <= dist(w, target) + 1e-9


def test_spectral_check_small_run(monkeypatch):
    """Table F runs end to end and Gate-S is defined for both optimisers."""
    monkeypatch.setattr(mc.cfg, "MC_T", 120)
    monkeypatch.setattr(mc.cfg, "MC_N_GRID", [8])
    monkeypatch.setattr(mc.cfg, "MC_D_WINDOWS", 4)
    monkeypatch.setattr(mc.cfg, "MC_D_CHUNK", 4)
    monkeypatch.setattr(mc.cfg, "MC_D_BOOT_B", 20)
    monkeypatch.setattr(mc.cfg, "MC_D_TRUTH_REPS", 100)
    rng = np.random.default_rng(5)
    calib = {"beta": rng.uniform(0.5, 1.5, 30), "sig_eps": rng.uniform(0.01, 0.025, 30),
             "mu_f": 0.0004, "sig_f": 0.012}
    # same random stream as Table D: Gate-R's loss is identical window by window
    s = dict(T=120, seed=mc.cfg.MC_SEED, truth_reps=100, boot_b=20, chunk=4)
    key, (params, tr) = mc._d_truth((calib, "unconstrained", 8, s))
    args = (calib, "unconstrained", 8, 0, params, tr, s)
    np.testing.assert_allclose([r["loss_Gate-R"] for r in mc._f_windows(args)],
                               [r["loss_Gate-R"] for r in mc._d_windows(args)], rtol=1e-12)
    table = mc.run_spectral_check(calib, n_jobs=1)
    assert list(table["optimiser"]) == ["unconstrained", "long-only"]
    assert np.isfinite(table.drop(columns="optimiser").to_numpy(float)).all()
    assert (table[["loss Gate-R", "loss Gate-S"]] > 0).all().all()


def test_backtest_weights_are_long_only_and_blocks_match_gate_r(monkeypatch):
    import pandas as pd

    import config as cfg
    import robustness
    from backtest import Backtest
    from strategies import equal_weight, min_variance
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-01", periods=500)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.015, (500, 5)), 0)), index=dates,
                          columns=[f"S{i}.NS" for i in range(5)])
    for k, v in {"START_DATE": str(dates[0].date()), "END_DATE": str(dates[-1].date()),
                 "OOS_START": str(dates[0].date()), "BOOT_B": 20, "N_JOBS": 1}.items():
        monkeypatch.setattr(cfg, k, v)
    bt = Backtest(prices, [("MinVar vs EW", min_variance, equal_weight)], use_cache=False, lookback=3)
    W, blocks = robustness.spectral_gate_weights(bt, "min_variance", "equal_weight")
    assert list(W.index) == list(bt.sim_dates)
    assert (W.values >= 0).all() and np.allclose(W.sum(axis=1), 1.0, atol=1e-6)
    gate_r = bt.ratio_gate_series("min_variance", "equal_weight")
    sums = blocks.groupby("date")[["D2", "V"]].sum()
    np.testing.assert_allclose(sums["D2"], gate_r["D2"].astype(float), rtol=1e-6)
    np.testing.assert_allclose(sums["V"], gate_r["V"].astype(float), rtol=1e-6)
    perf, spectrum, nets = robustness.run_spectral_gate(bt, bt.run_full(), bt.sim_dates[3])
    assert len(perf) == 1 and np.isfinite(perf.drop(columns="pair").to_numpy(float)).all()
    assert spectrum["D2_share"].sum() == pytest.approx(1.0) and spectrum["V_share"].sum() == pytest.approx(1.0)


def test_project_long_only_falls_back_to_valid_weights(monkeypatch):
    import strategies as strat

    class Failed:
        success, x, message = False, None, "forced failure"

    monkeypatch.setattr(strat, "minimize", lambda *a, **k: Failed())
    monkeypatch.setattr(strat, "FALLBACK_COUNTS", {})
    p = strat.project_long_only(np.array([0.7, 0.5, -0.2]), np.eye(3))
    assert p.min() >= 0 and p.sum() == pytest.approx(1.0)
    assert strat.FALLBACK_COUNTS == {"project_long_only": 1}
