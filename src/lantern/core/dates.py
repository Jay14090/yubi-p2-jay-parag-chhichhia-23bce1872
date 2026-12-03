"""Date arithmetic on integer day numbers.

Internally every date is an ``int`` counting days since 1970-01-01. This keeps vectorised
pricing in NumPy integer arithmetic and makes ordering and differences exact.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

EPOCH = dt.date(1970, 1, 1)
_EPOCH_ORDINAL = EPOCH.toordinal()
# Lookup tables cover 1900-01-01 .. 2199-12-31, far beyond any bond in scope.
_TABLE_START = dt.date(1900, 1, 1).toordinal() - _EPOCH_ORDINAL
_TABLE_END = dt.date(2199, 12, 31).toordinal() - _EPOCH_ORDINAL

IntArray = NDArray[np.int64]


def to_days(d: dt.date) -> int:
    """Day number of a calendar date."""
    return d.toordinal() - _EPOCH_ORDINAL


def from_days(n: int) -> dt.date:
    """Calendar date of a day number."""
    return dt.date.fromordinal(int(n) + _EPOCH_ORDINAL)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2:
        return 29 if is_leap(year) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def is_end_of_month(d: dt.date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: dt.date, months: int, end_of_month: bool = False) -> dt.date:
    """Shift by whole months, clamping the day to the target month length.

    With ``end_of_month`` true and ``d`` on a month end, the result is the target month end.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last = days_in_month(year, month)
    if end_of_month and is_end_of_month(d):
        return dt.date(year, month, last)
    return dt.date(year, month, min(d.day, last))


@lru_cache(maxsize=1)
def _ymd_tables() -> tuple[IntArray, IntArray, IntArray, IntArray]:
    n = _TABLE_END - _TABLE_START + 1
    days = np.arange(_TABLE_START, _TABLE_END + 1, dtype=np.int64)
    dates = days.astype("datetime64[D]")
    years = dates.astype("datetime64[Y]").astype(np.int64) + 1970
    months = dates.astype("datetime64[M]").astype(np.int64) % 12 + 1
    month = dates.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    dom = (dates - month_start).astype(np.int64) + 1
    next_month_start = (month + np.timedelta64(1, "M")).astype("datetime64[D]")
    month_len = (next_month_start - month_start).astype(np.int64)
    assert len(years) == n
    return years, months, dom, month_len


def ymd(days: IntArray) -> tuple[IntArray, IntArray, IntArray]:
    """Vectorised (year, month, day) of day numbers."""
    years, months, dom, _ = _ymd_tables()
    idx = np.asarray(days, dtype=np.int64) - _TABLE_START
    return years[idx], months[idx], dom[idx]


def month_length(days: IntArray) -> IntArray:
    """Vectorised length of the month containing each day number."""
    _, _, _, month_len = _ymd_tables()
    return month_len[np.asarray(days, dtype=np.int64) - _TABLE_START]


def parse_date(value: object) -> dt.date:
    """Parse a date from a date, datetime, or ISO / common string format."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%d %b %Y", "%Y%m%d"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return dt.date.fromisoformat(text[:10])
