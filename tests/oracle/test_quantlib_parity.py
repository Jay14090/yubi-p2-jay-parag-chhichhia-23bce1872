"""INV-3: the pricing core matches QuantLib within the stated tolerances.

QuantLib is a development-only dependency used as an independent oracle. Tolerances are
in ``lantern.core.tolerances``: 1e-8 per 100 face for prices, 1e-10 for yields.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import QuantLib as ql
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lantern.core.dates import add_months, from_days, to_days
from lantern.core.tolerances import PRICE_PARITY, YIELD_PARITY
from lantern.pricing import bond as sp
from lantern.pricing import engine as vp
from lantern.pricing.cashflows import BondTerms, build_cashflows
from tests.oracle.ql_helpers import (
    qd,
    ql_bond,
    ql_calendar,
    ql_duration,
    ql_prices,
    ql_yield,
)
from tests.strategies import DAY_COUNTS, bond_terms, sample_calendar

pytestmark = pytest.mark.oracle
MATURITY_BDC = "preceding"


def _qcal() -> ql.Calendar:
    return ql_calendar(sample_calendar())


QCAL = _qcal()


def _check(t: BondTerms, frac: float, y: float, eom: bool = False) -> None:
    cf = build_cashflows(t, sample_calendar(), MATURITY_BDC, eom)
    qb = ql_bond(t, QCAL, MATURITY_BDC, eom)
    lo, hi = int(cf.acc_start[0]), int(cf.maturity) - 1
    settle = lo + int(frac * (hi - lo))
    fs = sp.flows(cf, settle)
    clean = sp.clean_from_yield(fs, y)
    q_clean, q_accrued = ql_prices(qb, t, from_days(settle), y)
    assert abs(fs.accrued - q_accrued) < PRICE_PARITY
    assert abs(clean - q_clean) < PRICE_PARITY
    if q_clean > 0.0:
        mine = sp.yield_from_dirty(fs, clean + fs.accrued, 1e-14, 200, (-0.5, 5.0))
        assert abs(mine - ql_yield(qb, t, from_days(settle), q_clean)) < YIELD_PARITY
    mac, mod, conv = ql_duration(qb, t, from_days(settle), y)
    r = sp.risk(fs, y)
    assert r.macaulay == pytest.approx(mac, abs=1e-9)
    assert r.modified == pytest.approx(mod, abs=1e-9)
    assert r.convexity == pytest.approx(conv, rel=1e-9, abs=1e-8)


@settings(max_examples=1500, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(bond_terms(zero=False), st.floats(0.0, 0.999), st.floats(-0.01, 0.35))
def test_fixed_coupon_parity(t: BondTerms, frac: float, y: float) -> None:
    """INV-3: fixed-coupon bullets across every day count, frequency and BDC."""
    _check(t, frac, y)


@settings(max_examples=500, deadline=None)
@given(bond_terms(zero=True), st.floats(0.0, 0.999), st.floats(-0.01, 0.35))
def test_zero_coupon_parity(t: BondTerms, frac: float, y: float) -> None:
    """INV-3: zero-coupon bonds, including ICMA whole-period counting."""
    _check(t, frac, y)


@settings(max_examples=300, deadline=None)
@given(bond_terms(zero=False), st.floats(0.0, 0.999), st.floats(0.0, 0.3))
def test_end_of_month_parity(t: BondTerms, frac: float, y: float) -> None:
    """INV-3: end-of-month rule on month-end maturities."""
    m = t.maturity_date
    last = add_months(m.replace(day=1), 1) - dt.timedelta(days=1)
    eom_terms = BondTerms(
        t.isin,
        t.coupon_rate,
        t.frequency,
        t.day_count,
        t.bdc,
        min(t.issue_date, last - dt.timedelta(days=40)),
        last,
    )
    _check(eom_terms, frac, y, eom=True)


@settings(max_examples=300, deadline=None)
@given(
    st.sampled_from(DAY_COUNTS),
    st.sampled_from([1, 2, 4]),
    st.integers(4, 20),
    st.dates(dt.date(2028, 1, 1), dt.date(2045, 1, 1)),
    st.floats(0.0, 0.999),
    st.floats(0.0, 0.3),
    st.floats(0.02, 0.15),
    st.integers(1, 3),
)
def test_amortizing_and_step_coupon_parity(
    dc: str,
    freq: int,
    periods: int,
    maturity: dt.date,
    frac: float,
    y: float,
    rate: float,
    n_amort: int,
) -> None:
    """INV-3: amortizing principal schedules and step-up coupons."""
    months = 12 // freq
    issue = add_months(maturity, -periods * months)
    amort_dates = [add_months(maturity, -k * months) for k in range(n_amort)][::-1]
    fractions = [1.0 / n_amort] * n_amort
    fractions[-1] = 1.0 - sum(fractions[:-1])
    step_date = add_months(maturity, -(periods // 2) * months)
    t = BondTerms(
        "AMORT",
        rate,
        freq,
        dc,
        "following",
        issue,
        maturity,
        amortization=tuple(zip(amort_dates, fractions, strict=True)),
        steps=((step_date, rate + 0.01),),
    )
    _check(t, frac, y)


def test_universe_sweep_thousands_of_bonds() -> None:
    """INV-3: 3,000 seeded random bonds priced by the vectorised engine against QuantLib."""
    rng = np.random.default_rng(20261204)
    cal = sample_calendar()
    terms, settles, yields = [], [], []
    for i in range(3000):
        zero = rng.random() < 0.1
        freq = 0 if zero else int(rng.choice([1, 2, 4, 12]))
        months = 12 if zero else 12 // freq
        maturity = from_days(to_days(dt.date(2027, 1, 1)) + int(rng.integers(0, 365 * 25)))
        periods = int(rng.integers(1, max(2, 180 // months)))
        issue = add_months(maturity, -periods * months) + dt.timedelta(
            days=int(rng.integers(0, 25))
        )
        terms.append(
            BondTerms(
                f"B{i}",
                0.0 if zero else float(rng.uniform(0, 0.15)),
                freq,
                str(rng.choice(DAY_COUNTS)),
                str(rng.choice(["following", "modified_following", "preceding", "unadjusted"])),
                issue,
                maturity,
                zero_compounding=1,
            )
        )
        yields.append(float(rng.uniform(0.0, 0.2)))
    cfs = [build_cashflows(t, cal, MATURITY_BDC, False) for t in terms]
    for cf in cfs:
        lo, hi = int(cf.acc_start[0]), int(cf.maturity) - 1
        settles.append(lo + int(rng.random() * (hi - lo)))
    table = vp.CashflowTable.from_cashflows(cfs)
    batch = vp.prepare(table, np.arange(len(cfs)), np.array(settles))
    clean = vp.clean_from_yield(batch, np.array(yields))
    worst_price = worst_acc = 0.0
    for k, t in enumerate(terms):
        qc, qa = ql_prices(
            ql_bond(t, QCAL, MATURITY_BDC, False), t, from_days(settles[k]), yields[k]
        )
        worst_price = max(worst_price, abs(clean[k] - qc))
        worst_acc = max(worst_acc, abs(batch.accrued[k] - qa))
    assert worst_price < PRICE_PARITY
    assert worst_acc < PRICE_PARITY


@settings(max_examples=300, deadline=None)
@given(bond_terms(), st.floats(0.0, 0.999), st.floats(0.0, 0.12), st.floats(-0.01, 0.08))
def test_zspread_parity_flat_curve(t: BondTerms, frac: float, r: float, z: float) -> None:
    """INV-3: z-spread over a continuously compounded ACT/365F zero curve."""
    cf = build_cashflows(t, sample_calendar(), MATURITY_BDC, False)
    lo, hi = int(cf.acc_start[0]), int(cf.maturity) - 1
    settle = lo + int(frac * (hi - lo))
    fs = sp.flows(cf, settle)

    def curve(tt: np.ndarray) -> np.ndarray:
        return np.full_like(tt, r)

    dirty = sp.dirty_from_zspread(fs, curve, z)
    s = qd(from_days(settle))
    ql.Settings.instance().evaluationDate = s
    handle = ql.YieldTermStructureHandle(
        ql.FlatForward(s, r, ql.Actual365Fixed(), ql.Continuous, ql.Annual)
    )
    qb = ql_bond(t, QCAL, MATURITY_BDC, False)
    clean = dirty - fs.accrued
    q_z = ql.BondFunctions.zSpread(
        qb,
        ql.BondPrice(clean, ql.BondPrice.Clean),
        handle.currentLink(),
        ql.Actual365Fixed(),
        ql.Continuous,
        ql.Annual,
        s,
        1e-14,
        200,
        0.0,
    )
    assert abs(sp.zspread_from_dirty(fs, curve, dirty, 1e-14, 200, (-0.5, 5.0)) - q_z) < 1e-9
