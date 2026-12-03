"""Pricing edge cases: odd coupons, boundaries of a bond's life, leap years, extremes."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from lantern.core.dates import from_days, to_days
from lantern.pricing import bond as sp
from lantern.pricing.cashflows import BondTerms, build_cashflows
from tests.strategies import sample_calendar

BRACKET = (-0.5, 5.0)


def cf_of(t: BondTerms, maturity_bdc: str = "preceding"):  # type: ignore[no-untyped-def]
    return build_cashflows(t, sample_calendar(), maturity_bdc, False)


def at(t: BondTerms, d: dt.date) -> sp.FlowSet:
    return sp.flows(cf_of(t), to_days(d))


def test_zero_coupon_is_pure_discount() -> None:
    t = BondTerms(
        "Z",
        0.0,
        0,
        "ACT/365F",
        "unadjusted",
        dt.date(2024, 1, 10),
        dt.date(2029, 1, 10),
        zero_compounding=1,
    )
    fs = at(t, dt.date(2026, 1, 10))
    assert fs.accrued == 0.0
    years = (dt.date(2029, 1, 10) - dt.date(2026, 1, 10)).days / 365
    assert sp.dirty_from_yield(fs, 0.07) == pytest.approx(100 / 1.07**years, abs=1e-12)


def test_amortizing_price_is_per_outstanding_notional() -> None:
    t = BondTerms(
        "A",
        0.09,
        1,
        "ACT/ACT-ICMA",
        "unadjusted",
        dt.date(2022, 6, 1),
        dt.date(2027, 6, 1),
        amortization=((dt.date(2025, 6, 1), 0.5), (dt.date(2027, 6, 1), 0.5)),
    )
    on_coupon = at(t, dt.date(2025, 6, 1))
    assert on_coupon.outstanding == 50.0
    assert sp.clean_from_yield(on_coupon, 0.09) == pytest.approx(100.0, abs=1e-9)
    mid = at(t, dt.date(2025, 12, 1))
    assert mid.accrued == pytest.approx(9.0 * 183 / 365, abs=1e-12)


def test_short_first_coupon_is_prorated() -> None:
    t = BondTerms(
        "S", 0.10, 2, "ACT/ACT-ICMA", "unadjusted", dt.date(2025, 5, 1), dt.date(2030, 9, 15)
    )
    cf = cf_of(t)
    assert from_days(int(cf.acc_end[0])) == dt.date(2025, 9, 15)
    ref_days = (dt.date(2025, 9, 15) - dt.date(2025, 3, 15)).days
    assert cf.coupon[0] == pytest.approx(10.0 * 0.5 * 137 / ref_days, abs=1e-12)


def test_settlement_on_coupon_date_excludes_that_coupon() -> None:
    t = BondTerms("C", 0.08, 2, "30/360", "unadjusted", dt.date(2024, 3, 15), dt.date(2026, 3, 15))
    on = at(t, dt.date(2025, 3, 15))
    before = at(t, dt.date(2025, 3, 14))
    assert on.accrued == 0.0
    assert len(on.amounts) == len(before.amounts) - 1
    assert before.accrued == pytest.approx(4.0 * 179 / 180, abs=1e-12)


def test_one_day_before_maturity() -> None:
    t = BondTerms(
        "M", 0.08, 2, "ACT/365F", "unadjusted", dt.date(2024, 3, 15), dt.date(2026, 3, 16)
    )
    fs = at(t, dt.date(2026, 3, 15))
    assert len(fs.amounts) == 1
    dirty = sp.dirty_from_yield(fs, 0.08)
    assert dirty == pytest.approx(fs.amounts[0] / (1 + 0.04) ** (2 * fs.times[0]), abs=1e-12)
    assert sp.yield_from_dirty(fs, dirty, 1e-14, 200, BRACKET) == pytest.approx(0.08, abs=1e-8)


def test_holiday_maturity_moves_to_previous_business_day() -> None:
    t = BondTerms("H", 0.07, 1, "ACT/365F", "following", dt.date(2021, 8, 15), dt.date(2026, 8, 15))
    assert from_days(cf_of(t).maturity) == dt.date(2026, 8, 14)
    assert from_days(cf_of(t, "following").maturity) == dt.date(2026, 8, 17)


def test_leap_day_maturity_and_zero_icma_counting() -> None:
    t = BondTerms(
        "L",
        0.0,
        0,
        "ACT/ACT-ICMA",
        "unadjusted",
        dt.date(2020, 2, 29),
        dt.date(2028, 2, 29),
        zero_compounding=1,
    )
    # Notional ICMA periods step back 12 months at a time from 2028-02-29, so they run
    # 2027-02-28, 2026-02-28, 2025-02-28, 2024-02-28 (QuantLib semantics): from 2024-02-29
    # there are three whole periods plus 365 of 366 days.
    fs = at(t, dt.date(2024, 2, 29))
    assert fs.times[-1] == pytest.approx(3.0 + 365 / 366, abs=1e-12)
    fs2 = at(t, dt.date(2025, 8, 29))
    assert 2.4 < fs2.times[-1] < 2.6


def test_very_long_tenor_and_extreme_yields() -> None:
    t = BondTerms(
        "V", 0.075, 2, "ACT/ACT-ICMA", "following", dt.date(2025, 1, 15), dt.date(2075, 1, 15)
    )
    fs = at(t, dt.date(2026, 6, 30))
    deep_discount = sp.clean_from_yield(fs, 0.6)
    deep_premium = sp.clean_from_yield(fs, -0.01)
    assert 0 < deep_discount < 20
    assert deep_premium > 300
    for price in (deep_discount, deep_premium):
        y = sp.yield_from_dirty(fs, price + fs.accrued, 1e-14, 200, BRACKET)
        assert math.isfinite(y)
        assert sp.clean_from_yield(fs, y) == pytest.approx(price, abs=1e-8)


def test_accrued_never_negative_without_ex_coupon_periods() -> None:
    t = BondTerms(
        "N", 0.08, 4, "ACT/360", "modified_following", dt.date(2024, 1, 31), dt.date(2027, 1, 31)
    )
    cf = cf_of(t)
    for day in range(int(cf.acc_start[0]), cf.maturity):
        assert sp.flows(cf, day).accrued >= 0.0
