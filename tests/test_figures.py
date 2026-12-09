"""The trust-by-pair figure renders from a results dict (synthetic, no network)."""
import numpy as np
import pandas as pd

import config as cfg
import generate_figures


def test_trust_by_pair_figure_is_written(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "FIGURES_DIR", tmp_path)
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-31", periods=48, freq="ME")
    gate_r = {}
    for pair in ("MinVar vs EW", "MaxSharpe vs EW", "HRP vs ERC"):
        d2 = rng.uniform(1e-5, 4e-5, 48)
        v = rng.uniform(0.1, 0.9, 48) * d2
        gate_r[pair] = pd.DataFrame({"D2": d2, "V": v, "delta": 1 - v / d2}, index=idx)
    generate_figures.figure_trust_by_pair({"gate_r": gate_r})
    assert (tmp_path / "figure8_trust_by_pair.png").stat().st_size > 0
    assert (tmp_path / "figure8_trust_by_pair.pdf").exists()
