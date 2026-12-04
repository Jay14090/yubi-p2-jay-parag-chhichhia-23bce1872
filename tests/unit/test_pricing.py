from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from lantern.bench.bonds import random_bond_terms
from lantern.core.dates import to_days
from lantern.core.errors import ConventionError, SolverError
from lantern.core.tolerances import VECTOR_SCALAR_PARITY
from lantern.pricing import bond as sp
from lantern.pricing import engine as vp
from lantern.pricing.cashflows import BondTerms, build_cashflows
from tests.strategies import bond_terms, sample_calendar

BRACKET = (-0.5, 5.0)


def cashflows(t: BondTerms):  # type: ignore[no-untyped-def]
    return build_cashflows(t, sample_calendar(), "preceding", False)


def settle_in(t: BondTerms, frac: float) -> int:
    cf = cashflows(t)
    lo, hi = int(cf.acc_start[0]), int(cf.maturity) - 1
    return lo + int(frac * (hi - lo))


def test_par_bond_on_coupon_date_prices_at_par() -> None:
    """INV-5: a bond yielding its coupon on a coupon date prices at par with zero accrued."""
    t = BondTerms(
        "P", 0.08, 2, "ACT/ACT-ICMA", "unadjusted", dt.date(2024, 3, 15), dt.date(2034, 3, 15)
    )
    fs = sp.flows(cashflows(t), to_days(dt.date(2026, 9, 15)))
    assert fs.accrued == 0.0
    assert sp.clean_from_yield(fs, 0.08) == pytest.approx(100.0, abs=1e-10)


def test_accrued_counts_from_last_coupon() -> None:
    t = BondTerms(
        "P", 0.073, 1, "ACT/365F", "unadjusted", dt.date(2025, 1, 10), dt.date(2030, 1, 10)
    )
    fs = sp.flows(cashflows(t), to_days(dt.date(2026, 4, 10)))
    assert fs.accrued == pytest.approx(7.3 * 90 / 365, abs=1e-12)


@settings(max_examples=300)
@given(bond_terms(), st.floats(0.0, 0.999), st.floats(-0.02, 0.5), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_yield(t: BondTerms, frac: float, y: float, dy: float) -> None:
    """INV-4: price is strictly decreasing in yield."""
    fs = sp.flows(cashflows(t), settle_in(t, frac))
    assert sp.dirty_from_yield(fs, y + dy) < sp.dirty_from_yield(fs, y)


@settings(max_examples=300)
@given(bond_terms(), st.floats(0.0, 0.999), st.floats(-0.02, 0.6))
def test_yield_inverts_price(t: BondTerms, frac: float, y: float) -> None:
    """INV-4: yield-from-price inverts price-from-yield; INV-5: dirty = clean + accrued."""
    fs = sp.flows(cashflows(t), settle_in(t, frac))
    dirty = sp.dirty_from_yield(fs, y)
    assert sp.clean_from_yield(fs, y) + fs.accrued == pytest.approx(dirty, abs=1e-12)
    assert sp.yield_from_dirty(fs, dirty, 1e-13, 100, BRACKET) == pytest.approx(y, abs=1e-10)


def test_unconverged_or_unbracketed_yield_raises() -> None:
    """INV-14: an impossible price raises a typed error instead of returning garbage."""
    t = BondTerms(
        "P", 0.08, 2, "ACT/ACT-ICMA", "unadjusted", dt.date(2024, 3, 15), dt.date(2034, 3, 15)
    )
    fs = sp.flows(cashflows(t), to_days(dt.date(2026, 9, 15)))
    with pytest.raises(SolverError):
        sp.yield_from_dirty(fs, 10_000.0, 1e-12, 100, BRACKET)
    res = vp.yield_from_dirty(
        vp.prepare(
            vp.CashflowTable.from_cashflows([cashflows(t)]),
            np.array([0]),
            np.array([to_days(dt.date(2026, 9, 15))]),
        ),
        np.array([10_000.0]),
        1e-12,
        100,
        BRACKET,
    )
    assert not res.converged[0]
    with pytest.raises(SolverError):
        res.require("yield")


def test_settlement_outside_life_raises() -> None:
    t = BondTerms(
        "P", 0.08, 2, "ACT/ACT-ICMA", "unadjusted", dt.date(2024, 3, 15), dt.date(2034, 3, 15)
    )
    with pytest.raises(ConventionError):
        sp.flows(cashflows(t), to_days(dt.date(2034, 3, 15)))
    with pytest.raises(ConventionError):
        sp.flows(cashflows(t), to_days(dt.date(2024, 1, 1)))


def test_risk_measures_match_finite_differences() -> None:
    t = BondTerms(
        "P", 0.075, 2, "ACT/ACT-ICMA", "following", dt.date(2023, 6, 1), dt.date(2035, 6, 1)
    )
    fs = sp.flows(cashflows(t), to_days(dt.date(2026, 2, 3)))
    y, h = 0.081, 1e-6
    p0, up, dn = (sp.dirty_from_yield(fs, v) for v in (y, y + h, y - h))
    r = sp.risk(fs, y)
    assert r.modified == pytest.approx(-(up - dn) / (2 * h) / p0, rel=1e-7)
    assert r.convexity == pytest.approx((up - 2 * p0 + dn) / h**2 / p0, rel=1e-4)
    assert r.dv01 == pytest.approx((dn - up) / 2 * 1e-4 / h, rel=1e-6)


def test_zspread_roundtrip_and_duration() -> None:
    t = BondTerms(
        "P", 0.075, 2, "ACT/ACT-ICMA", "following", dt.date(2023, 6, 1), dt.date(2035, 6, 1)
    )
    fs = sp.flows(cashflows(t), to_days(dt.date(2026, 2, 3)))

    def curve(tt: np.ndarray) -> np.ndarray:
        return 0.065 + 0.004 * (1 - np.exp(-tt / 3))

    dirty = sp.dirty_from_zspread(fs, curve, 0.0123)
    assert sp.zspread_from_dirty(fs, curve, dirty, 1e-13, 100, BRACKET) == pytest.approx(
        0.0123, abs=1e-11
    )
    h = 1e-6
    numeric = (
        -(
            sp.dirty_from_zspread(fs, curve, 0.0123 + h)
            - sp.dirty_from_zspread(fs, curve, 0.0123 - h)
        )
        / (2 * h)
        / dirty
    )
    assert sp.spread_duration(fs, curve, 0.0123) == pytest.approx(numeric, rel=1e-7)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(bond_terms(), st.floats(0, 0.999), st.floats(-0.01, 0.4)), min_size=1, max_size=12
    )
)
def test_vectorised_engine_matches_scalar(cases: list[tuple[BondTerms, float, float]]) -> None:
    """Vectorised and scalar pricing paths agree to 1e-10 (prices, yields, risk, spreads)."""
    cfs = [cashflows(t) for t, _, _ in cases]
    table = vp.CashflowTable.from_cashflows(cfs)
    settles = np.array([settle_in(t, f) for t, f, _ in cases])
    ys = np.array([y for _, _, y in cases])
    batch = vp.prepare(table, np.arange(len(cases)), settles)
    dirty = vp.dirty_from_yield(batch, ys)
    solved = vp.yield_from_dirty(batch, dirty, 1e-13, 200, BRACKET).require("yield")
    risk = vp.risk(batch, ys)
    rates = 0.06 + 0.01 * batch.curve_times / (1 + batch.curve_times)
    zd = vp.dirty_from_zspread(batch, rates, np.full(len(cases), 0.015))
    for k, cf in enumerate(cfs):
        fs = sp.flows(cf, int(settles[k]))
        assume(np.isfinite(dirty[k]))
        assert dirty[k] == pytest.approx(sp.dirty_from_yield(fs, ys[k]), abs=VECTOR_SCALAR_PARITY)
        assert batch.accrued[k] == pytest.approx(fs.accrued, abs=VECTOR_SCALAR_PARITY)
        assert solved[k] == pytest.approx(ys[k], abs=VECTOR_SCALAR_PARITY)
        sr = sp.risk(fs, ys[k])
        assert risk.modified[k] == pytest.approx(sr.modified, abs=VECTOR_SCALAR_PARITY)
        assert risk.convexity[k] == pytest.approx(sr.convexity, rel=1e-12, abs=1e-9)

        def curve(tt: np.ndarray) -> np.ndarray:
            return 0.06 + 0.01 * tt / (1 + tt)

        assert zd[k] == pytest.approx(
            sp.dirty_from_zspread(fs, curve, 0.015), abs=VECTOR_SCALAR_PARITY
        )


def test_batch_subset_and_active_set_solver_match_full_batch() -> None:
    """Restricting a batch to some requests changes nothing for those requests, so the
    active-set Newton gives the same yields and z-spreads as solving each bond alone."""

    rng = np.random.default_rng(11)
    terms, yields = random_bond_terms(rng, 400)
    cfs = [build_cashflows(t, sample_calendar(), "preceding", False) for t in terms]
    settles = np.array(
        [int(c.acc_start[0]) + (int(c.maturity) - int(c.acc_start[0])) // 2 for c in cfs]
    )
    table = vp.CashflowTable.from_cashflows(cfs)
    full = vp.prepare(table, np.arange(len(cfs)), settles)
    rows = np.sort(rng.choice(len(cfs), 120, replace=False))
    part, flows = full.subset(rows)
    y = np.asarray(yields)
    np.testing.assert_array_equal(
        vp.dirty_from_yield(part, y[rows]), vp.dirty_from_yield(full, y)[rows]
    )
    dirty = vp.dirty_from_yield(full, y)
    solved = vp.yield_from_dirty(full, dirty, 1e-12, 100, (-0.5, 5.0)).require("yield")
    one_by_one = np.array(
        [
            vp.yield_from_dirty(
                vp.prepare(table, np.array([k]), settles[k : k + 1]),
                dirty[k : k + 1],
                1e-12,
                100,
                (-0.5, 5.0),
            ).require("yield")[0]
            for k in range(0, len(cfs), 37)
        ]
    )
    np.testing.assert_array_equal(solved[::37], one_by_one)
    zr = np.full(full.amounts.size, 0.06)
    z = vp.zspread_from_dirty(full, zr, dirty, 1e-12, 100, (-0.5, 5.0)).require("z")
    np.testing.assert_allclose(vp.dirty_from_zspread(full, zr, z), dirty, atol=1e-8)
    assert flows.size == part.amounts.size
