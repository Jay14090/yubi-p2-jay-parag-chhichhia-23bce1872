"""Stress scenarios transform only the observed market, from the start day on."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lantern.core.config import LanternConfig
from lantern.evaluate.stress import DROUGHT_DAYS, build_scenario, run_scenario
from lantern.ingest.adapters import load_market
from lantern.model.pipeline import ModelFit


@pytest.fixture(scope="module")
def ingest(small_market: Path, small_cfg: LanternConfig):  # type: ignore[no-untyped-def]
    return load_market(small_market / "data", small_cfg)


def test_rate_shock_moves_only_post_start_yields(ingest, small_fit: ModelFit) -> None:  # type: ignore[no-untyped-def]
    before = ingest.market.trades.copy()
    sc = build_scenario(ingest, small_fit, "rate_shock")
    after = sc.ingest.market.trades
    post = after["day"].to_numpy() >= sc.start_day
    assert post.any() and (~post).any()
    dy = after["yld"].to_numpy() - before["yld"].to_numpy()
    np.testing.assert_allclose(dy[post], 0.01, atol=1e-12)
    np.testing.assert_allclose(dy[~post], 0.0, atol=0.0)
    assert np.all(after["price"].to_numpy()[post] < before["price"].to_numpy()[post])
    # the input market is not mutated
    assert ingest.market.trades.equals(before)
    c_post = sc.ingest.market.curve["day"].to_numpy() >= sc.start_day
    dc = sc.ingest.market.curve["yld"].to_numpy() - ingest.market.curve["yld"].to_numpy()
    np.testing.assert_allclose(dc[c_post], 0.01, atol=1e-12)


def test_credit_event_adds_dated_downgrade(ingest, small_fit: ModelFit) -> None:  # type: ignore[no-untyped-def]
    sc = build_scenario(ingest, small_fit, "credit_event")
    added = sc.ingest.market.ratings
    row = added[added["agency"] == "SCENARIO"]
    assert len(row) == 1
    assert int(row["day"].iloc[0]) == sc.start_day
    scale = small_fit.data.scale
    old, new = row["old_rating"].iloc[0], row["new_rating"].iloc[0]
    assert scale.scale.index(new) > scale.scale.index(old)
    assert sc.detail["issuer"] == row["issuer_id"].iloc[0]


def test_drought_removes_trades_in_window(ingest, small_fit: ModelFit) -> None:  # type: ignore[no-untyped-def]
    sc = build_scenario(ingest, small_fit, "liquidity_drought")
    d = sc.ingest.market.trades["day"].to_numpy()
    assert not np.any((d >= sc.start_day) & (d < sc.start_day + DROUGHT_DAYS))
    assert len(sc.ingest.market.trades) < len(ingest.market.trades)


def test_unknown_scenario_rejected(ingest, small_fit: ModelFit) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="unknown scenario"):
        build_scenario(ingest, small_fit, "meteor")


def test_run_scenario_reports_static_and_adaptive(  # type: ignore[no-untyped-def]
    ingest, small_fit: ModelFit, small_cfg: LanternConfig
) -> None:
    out = run_scenario(ingest, small_cfg, small_fit, "sector_stress")
    for method in ("lantern_mondrian", "lantern_aci"):
        cov = out[method]["post_coverage_90"]
        assert cov["n"] > 0 and 0.0 <= cov["coverage"] <= 1.0
        assert out[method]["post_mean_width_90"] > 0
    assert out["weekly_coverage_90"] and all(w["n"] > 0 for w in out["weekly_coverage_90"])
