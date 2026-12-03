"""Coupon schedule generation.

Dates are generated backward from maturity in whole coupon periods (so any irregular stub is
the first period), then adjusted with the bond's business-day convention. The maturity date
uses its own convention (``conventions.maturity_bdc``). With the end-of-month rule on and a
maturity that is a business month end, every intermediate date is moved to its calendar
month end and then adjusted. The algorithm follows QuantLib's ``DateGeneration::Backward``
rule so the oracle tests compare like with like.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from lantern.calendar.business import BusinessCalendar
from lantern.core.dates import add_months, days_in_month, from_days, is_end_of_month, to_days
from lantern.core.errors import ConventionError


@dataclass(frozen=True)
class Schedule:
    """Adjusted schedule dates (day numbers) and regularity of each period.

    ``is_regular[i]`` describes the period ending at ``dates[i + 1]``.
    """

    dates: tuple[int, ...]
    is_regular: tuple[bool, ...]
    tenor_months: int


def generate_schedule(
    effective: dt.date,
    termination: dt.date,
    frequency: int,
    calendar: BusinessCalendar,
    bdc: str,
    termination_bdc: str,
    end_of_month: bool,
) -> Schedule:
    """Backward schedule from ``termination`` to ``effective`` with ``frequency`` per year."""
    if frequency not in (1, 2, 4, 12):
        raise ConventionError(f"unsupported coupon frequency {frequency}")
    if termination <= effective:
        raise ConventionError("termination date must be after effective date")
    months = 12 // frequency
    eom = end_of_month and is_end_of_month(termination)

    def adj(d: dt.date) -> int:
        return calendar.adjust(to_days(d), bdc)

    dates: list[dt.date] = [termination]
    regular: list[bool] = []
    periods = 1
    while True:
        temp = add_months(termination, -periods * months, end_of_month=eom)
        if temp < effective:
            break
        if adj(dates[-1]) != adj(temp):
            dates.append(temp)
            regular.append(True)
        periods += 1
    if adj(dates[-1]) != adj(effective):
        dates.append(effective)
        regular.append(False)
    dates.reverse()
    regular.reverse()

    days = [to_days(d) for d in dates]
    if bdc != "unadjusted":
        days[0] = calendar.adjust(days[0], bdc)
    if termination_bdc != "unadjusted":
        days[-1] = calendar.adjust(days[-1], termination_bdc)
    business_eom = end_of_month and calendar.is_end_of_month(to_days(termination))
    for i in range(1, len(days) - 1):
        if business_eom:
            d = from_days(days[i])
            month_end = to_days(d.replace(day=days_in_month(d.year, d.month)))
            days[i] = calendar.adjust(month_end, bdc)
        else:
            days[i] = calendar.adjust(days[i], bdc)

    if len(days) >= 2 and days[-2] >= days[-1]:
        if len(regular) >= 2:
            regular[-2] = days[-2] == days[-1]
        days[-2] = days[-1]
        days.pop()
        regular.pop()
    if len(days) >= 2 and days[1] <= days[0]:
        if len(regular) > 1:
            regular[1] = days[1] == days[0]
        days[1] = days[0]
        days.pop(0)
        regular.pop(0)
    return Schedule(tuple(days), tuple(regular), months)


def stub_reference_start(
    schedule: Schedule, calendar: BusinessCalendar, bdc: str, end_of_month: bool
) -> int:
    """Notional start of an irregular first period: one tenor before its end.

    Uses calendar advancement semantics: with the end-of-month rule and a period end that
    is a month end, the result is the corresponding month end; otherwise it is adjusted.
    """
    end = schedule.dates[1]
    end_date = from_days(end)
    shifted = add_months(end_date, -schedule.tenor_months)
    if end_of_month:
        if bdc == "unadjusted" and is_end_of_month(end_date):
            return to_days(shifted.replace(day=days_in_month(shifted.year, shifted.month)))
        if bdc != "unadjusted" and calendar.is_end_of_month(end):
            return calendar.end_of_month(to_days(shifted))
    return calendar.adjust(to_days(shifted), bdc)
