from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lantern.core.config import LanternConfig
from lantern.ingest import load_market
from lantern.synth import generate, write_output
from lantern.synth.market import isin_check_digit


@pytest.fixture(scope="module")
def small(cfg: LanternConfig):  # type: ignore[no-untyped-def]
    return generate(cfg, n_bonds=150, n_days=80, seed=11)


def test_generator_is_deterministic(cfg: LanternConfig, small) -> None:  # type: ignore[no-untyped-def]
    """INV-1 (generator): same config and seed give identical outputs."""
    again = generate(cfg, n_bonds=150, n_days=80, seed=11)
    for name in ("bonds", "trades", "curve", "ratings", "truth_trades", "truth_daily"):
        pd.testing.assert_frame_equal(getattr(small, name), getattr(again, name))
    other = generate(cfg, n_bonds=150, n_days=80, seed=12)
    assert not small.trades.equals(other.trades)


def test_isin_check_digits_are_valid(small) -> None:  # type: ignore[no-untyped-def]
    assert isin_check_digit("US037833100") == 5  # Apple Inc., a published ISIN
    for isin in small.bonds["isin"]:
        assert len(isin) == 12
        assert isin_check_digit(isin[:11]) == int(isin[11])


def test_heavy_tailed_activity_and_structure(cfg: LanternConfig) -> None:
    out = generate(cfg, n_bonds=600, n_days=120, seed=5)
    counts = out.trades["isin"].value_counts()
    never = len(out.bonds) - len(counts)
    top_decile_share = counts.sort_values(ascending=False).iloc[: len(out.bonds) // 10].sum() / (
        counts.sum()
    )
    assert never > 0.1 * len(out.bonds)
    assert top_decile_share > 0.5
    assert {"AAA", "AA+", "AA", "AA-"} & set(out.bonds["rating"])
    assert out.manifest["n_trades"] == len(out.trades) == len(out.truth_trades)
    assert np.isfinite(out.truth_trades[["true_clean", "true_z_bps"]].to_numpy()).all()


def test_noise_shrinks_with_trade_size(cfg: LanternConfig) -> None:
    out = generate(cfg, n_bonds=400, n_days=150, seed=3)
    merged = out.trades.merge(out.truth_trades, on="trade_id")
    clean = merged[~merged["is_outlier"]]
    small_lots = clean[clean["notional"] < 0.5e7]["noise_bps"].std()
    blocks = clean[clean["notional"] > 5e7]["noise_bps"].std()
    assert small_lots > 1.5 * blocks


def test_written_sample_ingests_cleanly(tmp_path: Path, cfg: LanternConfig, small) -> None:  # type: ignore[no-untyped-def]
    write_output(small, tmp_path / "data", tmp_path / "truth")
    assert not list((tmp_path / "data").glob("*truth*"))
    res = load_market(tmp_path / "data", cfg)
    assert len(res.market.trades) >= 0.99 * len(small.trades)
    assert len(res.market.bonds) == len(small.bonds)
