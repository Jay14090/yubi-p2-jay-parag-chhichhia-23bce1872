"""QuantLib equivalents of Lantern bonds.

QuantLib is a development-only dependency and an independent oracle: the parity tests and
``lantern bench`` import this module; the runtime never does."""

from __future__ import annotations

import datetime as dt

import QuantLib as ql

from lantern.calendar.business import BusinessCalendar
from lantern.core.dates import from_days
from lantern.pricing.cashflows import BondTerms

QL_DC = {
    "ACT/ACT-ICMA": ql.ActualActual(ql.ActualActual.ISMA),
    "ACT/365F": ql.Actual365Fixed(),
    "ACT/360": ql.Actual360(),
    "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
    "30E/360": ql.Thirty360(ql.Thirty360.European),
}
QL_BDC = {
    "following": ql.Following,
    "modified_following": ql.ModifiedFollowing,
    "preceding": ql.Preceding,
    "unadjusted": ql.Unadjusted,
}
QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def ql_calendar(cal: BusinessCalendar) -> ql.Calendar:
    bespoke = ql.BespokeCalendar("lantern")
    for wd in cal.weekend_days:
        bespoke.addWeekend((wd + 1) % 7 + 1)  # QuantLib: Sunday=1 .. Saturday=7
    for h in cal.holidays:
        d = from_days(h)
        if 1950 <= d.year <= 2150:
            bespoke.addHoliday(qd(d))
    return bespoke


def ql_bond(terms: BondTerms, cal: ql.Calendar, maturity_bdc: str, eom: bool) -> ql.Bond:
    dc = QL_DC[terms.day_count]
    bdc = QL_BDC[terms.bdc]
    if terms.is_zero:
        maturity = cal.adjust(qd(terms.maturity_date), QL_BDC[maturity_bdc])
        return ql.ZeroCouponBond(
            0, cal, 100.0, maturity, ql.Unadjusted, 100.0, cal.adjust(qd(terms.issue_date), bdc)
        )
    schedule = ql.Schedule(
        qd(terms.issue_date),
        qd(terms.maturity_date),
        ql.Period(QL_FREQ[terms.frequency]),
        cal,
        bdc,
        QL_BDC[maturity_bdc],
        ql.DateGeneration.Backward,
        eom,
    )
    pay_bdc = bdc
    n = len(schedule) - 1
    rates = []
    for k in range(n):
        start = schedule[k]
        rate = terms.coupon_rate
        for d, r in terms.steps:
            if qd(d) <= start:
                rate = r
        rates.append(rate)
    if terms.amortization:
        notionals = [100.0] * n
        remaining = 100.0
        ends = [schedule[k + 1] for k in range(n)]
        paid: dict[int, float] = {}
        for d, frac in terms.amortization:
            is_final = d == terms.maturity_date
            day = cal.adjust(qd(d), QL_BDC[maturity_bdc] if is_final else bdc)
            paid[ends.index(day)] = paid.get(ends.index(day), 0.0) + 100.0 * frac
        for k in range(n):
            notionals[k] = remaining
            remaining -= paid.get(k, 0.0)
        return ql.AmortizingFixedRateBond(0, notionals, schedule, rates, dc, pay_bdc, schedule[0])
    return ql.FixedRateBond(0, 100.0, schedule, rates, dc, pay_bdc, 100.0, schedule[0])


def ql_prices(bond: ql.Bond, terms: BondTerms, settle: dt.date, y: float) -> tuple[float, float]:
    """(clean, accrued) per 100 outstanding at settlement for a compounded yield."""
    dc = QL_DC[terms.day_count]
    freq = ql.Annual if terms.is_zero else QL_FREQ[terms.frequency]
    if terms.is_zero:
        freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[
            terms.zero_compounding
        ]
    s = qd(settle)
    clean = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, freq, s)
    accrued = ql.BondFunctions.accruedAmount(bond, s)
    return clean, accrued


def ql_yield(bond: ql.Bond, terms: BondTerms, settle: dt.date, clean: float) -> float:
    dc = QL_DC[terms.day_count]
    freq = ql.Annual if terms.is_zero else QL_FREQ[terms.frequency]
    if terms.is_zero:
        freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[
            terms.zero_compounding
        ]
    price = ql.BondPrice(clean, ql.BondPrice.Clean)
    return float(
        ql.BondFunctions.bondYield(
            bond, price, dc, ql.Compounded, freq, qd(settle), 1e-14, 200, 0.05
        )
    )


def ql_duration(
    bond: ql.Bond, terms: BondTerms, settle: dt.date, y: float
) -> tuple[float, float, float]:
    dc = QL_DC[terms.day_count]
    freq = QL_FREQ.get(terms.frequency, ql.Annual)
    if terms.is_zero:
        freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[
            terms.zero_compounding
        ]
    rate = ql.InterestRate(y, dc, ql.Compounded, freq)
    s = qd(settle)
    mac = ql.BondFunctions.duration(bond, rate, ql.Duration.Macaulay, s)
    mod = ql.BondFunctions.duration(bond, rate, ql.Duration.Modified, s)
    conv = ql.BondFunctions.convexity(bond, rate, s)
    return mac, mod, conv


QUANTLIB_VERSION = str(ql.__version__)
