"""Performance smoke tests: generous budgets (about 20x the measured cost in
bench/results.json) that catch an accidental return to per-row Python loops."""

from __future__ import annotations

import time
from pathlib import Path

from lantern.bench.harness import pricing
from lantern.core.config import LanternConfig, load_config
from lantern.ingest.adapters import load_market
from lantern.valuation import value_as_of

ROOT = Path(__file__).resolve().parents[2]


def test_vectorised_pricing_budget() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    res = pricing(cfg, n_parity=20, n_speed=2000)["vectorised_vs_scalar"]
    assert res["price_from_yield"]["vectorised_us_per_bond"] < 25.0
    assert res["yield_from_price"]["vectorised_us_per_bond"] < 500.0
    assert res["price_from_yield"]["speedup"] > 1.0


def test_small_market_valuation_budget(small_market: Path, small_cfg: LanternConfig) -> None:
    ingest = load_market(small_market / "data", small_cfg)
    as_of = int(ingest.market.trades["day"].max())
    t0 = time.perf_counter()
    frame = value_as_of(ingest, small_cfg, as_of)
    assert time.perf_counter() - t0 < 120.0
    assert len(frame) > 0
