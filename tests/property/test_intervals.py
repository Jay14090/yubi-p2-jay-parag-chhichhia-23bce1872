from __future__ import annotations

import datetime as dt

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.calibration.intervals import clean_from_spread, map_intervals, spread_bounds
from lantern.core.config import LanternConfig
from lantern.pricing import engine
from lantern.pricing.cashflows import BondTerms, build_cashflows
from tests.strategies import bond_terms, sample_calendar


def _batch(t: BondTerms, frac: float) -> engine.Batch:
    cf = build_cashflows(t, sample_calendar(), "preceding", False)
    lo, hi = int(cf.acc_start[0]), int(cf.maturity) - 1
    settle = lo + int(frac * (hi - lo))
    return engine.prepare(
        engine.CashflowTable.from_cashflows([cf]), np.array([0]), np.array([settle])
    )


@settings(max_examples=80, deadline=None)
@given(
    bond_terms(),
    st.floats(0.0, 0.99),
    st.floats(0.03, 0.09),
    st.floats(-50, 900),
    st.floats(0.5, 120.0),
    st.lists(st.floats(0.1, 4.0), min_size=3, max_size=3),
)
def test_intervals_finite_nested_contain_point_and_map_exactly(
    cfg: LanternConfig,
    t: BondTerms,
    frac: float,
    rate: float,
    mean: float,
    sigma: float,
    mults: list[float],
) -> None:
    """INV-6: intervals are finite, nested across levels, contain the point estimate, and
    price (and yield) intervals are the exact images of spread intervals."""
    b = _batch(t, frac)
    zr = np.full(len(b.curve_times), rate)
    m = np.maximum.accumulate(np.array([mults]), axis=1)  # nested multipliers (calibrator)
    lo, hi = spread_bounds(np.array([mean]), np.array([sigma]), m)
    iv = map_intervals(b, zr, (0.8, 0.9, 0.95), lo, hi, cfg.solver)
    point_price = clean_from_spread(b, zr, np.array([mean]))[0]
    for arr in (iv.spread_lo, iv.spread_hi, iv.price_lo, iv.price_hi, iv.yield_lo, iv.yield_hi):
        assert np.all(np.isfinite(arr))
    assert np.all(np.diff(iv.spread_lo, axis=1) <= 0)
    assert np.all(np.diff(iv.spread_hi, axis=1) >= 0)
    assert np.all(np.diff(iv.price_lo, axis=1) <= 1e-12)
    assert np.all(np.diff(iv.price_hi, axis=1) >= -1e-12)
    assert np.all(iv.spread_lo <= mean) and np.all(mean <= iv.spread_hi)
    assert np.all(iv.price_lo <= point_price + 1e-12) and np.all(point_price <= iv.price_hi + 1e-12)
    for j in range(3):
        assert iv.price_lo[0, j] == clean_from_spread(b, zr, hi[:, j])[0]
        assert iv.price_hi[0, j] == clean_from_spread(b, zr, lo[:, j])[0]
        assert iv.yield_lo[0, j] <= iv.yield_hi[0, j]


def test_duration_approximation_breaks_for_long_tenor_wide_intervals(cfg: LanternConfig) -> None:
    """Why the exact map matters: for a 15-year 8% annual bond at 300 bps +/- 300 bps, a
    first-order duration map misplaces the interval bounds by points of price, and the exact
    interval is asymmetric around the point price."""
    t = BondTerms("X", 0.08, 1, "ACT/365F", "following", dt.date(2025, 1, 15), dt.date(2040, 1, 15))
    b = _batch(t, 0.0)
    zr = np.full(len(b.curve_times), 0.07)
    z0, half = 300.0, 300.0
    p0 = clean_from_spread(b, zr, np.array([z0]))[0]
    dirty0 = p0 + b.accrued[0]
    dur = engine.spread_duration(b, zr, np.array([z0 / 1e4]))[0]
    exact_lo = clean_from_spread(b, zr, np.array([z0 + half]))[0]
    exact_hi = clean_from_spread(b, zr, np.array([z0 - half]))[0]
    approx_lo = p0 - dirty0 * dur * half / 1e4
    approx_hi = p0 + dirty0 * dur * half / 1e4
    assert abs(exact_lo - approx_lo) > 2.0
    assert abs(exact_hi - approx_hi) > 2.0
    assert (exact_hi - p0) - (p0 - exact_lo) > 3.0
