"""Cash flow generation.

A bond's cash flows are described period by period. For coupon period ``k`` with accrual
dates ``[s_k, e_k]``, reference period ``[r_k, R_k]`` and outstanding notional ``N_k`` (per
100 of original face), the coupon paid on ``e_k`` is ``c_k * N_k * yf(s_k, e_k)`` and the
principal repaid on ``e_k`` is ``N_k - N_{k+1}``. Payment dates equal adjusted accrual end
dates. Amounts are stored per 100 of original face.

Zero-coupon bonds have no coupons. Under ACT/ACT ICMA they carry notional annual periods
counted back from maturity so that discount times follow ICMA whole-period counting; under
other conventions discount time is the direct year fraction from settlement to maturity.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from lantern.calendar.business import BusinessCalendar
from lantern.core.dates import add_months, from_days, to_days
from lantern.core.errors import ConventionError
from lantern.pricing.daycount import ACT_ACT_ICMA, day_count_code, icma_months, year_fraction
from lantern.pricing.schedule import generate_schedule, stub_reference_start

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BondTerms:
    """Contractual terms needed to generate cash flows (independent of the record model)."""

    isin: str
    coupon_rate: float
    frequency: int
    day_count: str
    bdc: str
    issue_date: dt.date
    maturity_date: dt.date
    amortization: tuple[tuple[dt.date, float], ...] = ()
    steps: tuple[tuple[dt.date, float], ...] = ()
    zero_compounding: int = 1

    @property
    def is_zero(self) -> bool:
        return self.frequency == 0

    @property
    def compounding(self) -> int:
        """Yield compounding frequency: the coupon frequency, or the zero-coupon convention."""
        return self.zero_compounding if self.is_zero else self.frequency


@dataclass(frozen=True)
class BondCashflows:
    """Per-period cash flow description of one bond (arrays have one entry per period)."""

    isin: str
    dc: int
    compounding: int
    direct_time: bool
    acc_start: IntArray
    acc_end: IntArray
    ref_start: IntArray
    ref_end: IntArray
    period_years: FloatArray
    yf: FloatArray
    rate: FloatArray
    nominal: FloatArray
    coupon: FloatArray
    principal: FloatArray
    maturity: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "maturity", int(self.acc_end[-1]))

    @property
    def n_periods(self) -> int:
        return len(self.acc_end)


def _rate_for(start: int, base: float, steps: Sequence[tuple[dt.date, float]]) -> float:
    rate = base
    for date, step_rate in steps:
        if to_days(date) <= start:
            rate = step_rate
    return rate


def build_cashflows(
    terms: BondTerms, calendar: BusinessCalendar, maturity_bdc: str, end_of_month: bool
) -> BondCashflows:
    """Generate the period table for one bond."""
    dc = day_count_code(terms.day_count)
    if terms.is_zero:
        return _zero_cashflows(terms, calendar, maturity_bdc, dc)

    sched = generate_schedule(
        terms.issue_date,
        terms.maturity_date,
        terms.frequency,
        calendar,
        terms.bdc,
        maturity_bdc,
        end_of_month,
    )
    dates = np.array(sched.dates, dtype=np.int64)
    n = len(dates) - 1
    acc_start, acc_end = dates[:-1], dates[1:]
    ref_start = acc_start.copy()
    ref_end = acc_end.copy()
    if not sched.is_regular[0]:
        ref_start[0] = stub_reference_start(sched, calendar, terms.bdc, end_of_month)

    redemption = np.zeros(n)
    if terms.amortization:
        end_index = {int(d): k for k, d in enumerate(acc_end)}
        for date, fraction in terms.amortization:
            is_final = date == terms.maturity_date
            day = calendar.adjust(to_days(date), maturity_bdc if is_final else terms.bdc)
            if day not in end_index:
                raise ConventionError(
                    f"{terms.isin}: amortization date {date} is not a coupon date"
                )
            redemption[end_index[day]] += 100.0 * fraction
    else:
        redemption[-1] = 100.0
    nominal = 100.0 - np.concatenate([[0.0], np.cumsum(redemption)[:-1]])

    rate = np.array([_rate_for(int(s), terms.coupon_rate, terms.steps) for s in acc_start])
    period_years = np.array(
        [icma_months(int(a), int(b)) / 12.0 for a, b in zip(ref_start, ref_end, strict=True)]
    )
    yf = np.array(
        [
            year_fraction(dc, int(s), int(e), int(rs), int(re))
            for s, e, rs, re in zip(acc_start, acc_end, ref_start, ref_end, strict=True)
        ]
    )
    return BondCashflows(
        isin=terms.isin,
        dc=dc,
        compounding=terms.compounding,
        direct_time=False,
        acc_start=acc_start,
        acc_end=acc_end,
        ref_start=ref_start,
        ref_end=ref_end,
        period_years=period_years,
        yf=yf,
        rate=rate,
        nominal=nominal,
        coupon=rate * nominal * yf,
        principal=redemption,
    )


def _zero_cashflows(
    terms: BondTerms, calendar: BusinessCalendar, maturity_bdc: str, dc: int
) -> BondCashflows:
    issue = calendar.adjust(to_days(terms.issue_date), terms.bdc)
    maturity = calendar.adjust(to_days(terms.maturity_date), maturity_bdc)
    if dc == ACT_ACT_ICMA:
        ends = [maturity]
        current = add_months(from_days(maturity), -12)
        starts = [to_days(current)]
        while starts[-1] > issue:
            ends.append(starts[-1])
            current = add_months(current, -12)
            starts.append(to_days(current))
        acc_start = np.array(starts[::-1], dtype=np.int64)
        acc_end = np.array(ends[::-1], dtype=np.int64)
        direct = False
    else:
        acc_start = np.array([issue], dtype=np.int64)
        acc_end = np.array([maturity], dtype=np.int64)
        direct = True
    n = len(acc_end)
    period_years = np.array(
        [icma_months(int(a), int(b)) / 12.0 for a, b in zip(acc_start, acc_end, strict=True)]
    )
    yf = (
        period_years.copy()
        if dc == ACT_ACT_ICMA
        else np.array([year_fraction(dc, int(acc_start[0]), int(acc_end[0]))])
    )
    principal = np.zeros(n)
    principal[-1] = 100.0
    return BondCashflows(
        isin=terms.isin,
        dc=dc,
        compounding=terms.compounding,
        direct_time=direct,
        acc_start=acc_start,
        acc_end=acc_end,
        ref_start=acc_start.copy(),
        ref_end=acc_end.copy(),
        period_years=period_years,
        yf=yf,
        rate=np.zeros(n),
        nominal=np.full(n, 100.0),
        coupon=np.zeros(n),
        principal=principal,
    )
