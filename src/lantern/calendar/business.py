"""Business-day calendar with table-driven, vectorised adjustment.

A calendar is a set of weekend weekdays plus an explicit holiday list loaded from a data file.
Adjustment conventions follow ISDA definitions:

* ``following``: next business day.
* ``modified_following``: next business day unless that crosses into the next month, then
  the previous business day.
* ``preceding``: previous business day.
* ``unadjusted``: the date itself.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lantern.core.dates import days_in_month, from_days, to_days, ymd
from lantern.core.errors import ConventionError, DataError

_RANGE_START = to_days(dt.date(1950, 1, 1))
_RANGE_END = to_days(dt.date(2150, 12, 31))

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BusinessCalendar:
    """Weekends plus explicit holidays, with O(1) adjustment through lookup tables."""

    weekend_days: frozenset[int]
    holidays: frozenset[int] = field(default_factory=frozenset)
    name: str = "calendar"

    @cached_property
    def _is_business(self) -> NDArray[np.bool_]:
        days = np.arange(_RANGE_START, _RANGE_END + 1, dtype=np.int64)
        weekday = (days + 3) % 7  # 1970-01-01 was a Thursday (weekday 3)
        business = ~np.isin(weekday, list(self.weekend_days))
        if self.holidays:
            hol = np.fromiter(self.holidays, dtype=np.int64)
            hol = hol[(hol >= _RANGE_START) & (hol <= _RANGE_END)]
            business[hol - _RANGE_START] = False
        return business

    @cached_property
    def _next_business(self) -> IntArray:
        business = self._is_business
        idx = np.where(business, np.arange(len(business)), len(business))
        nxt = np.minimum.accumulate(idx[::-1])[::-1]
        return nxt.astype(np.int64) + _RANGE_START

    @cached_property
    def _prev_business(self) -> IntArray:
        business = self._is_business
        idx = np.where(business, np.arange(len(business)), -1)
        prv = np.maximum.accumulate(idx)
        return prv.astype(np.int64) + _RANGE_START

    @cached_property
    def _business_ordinal(self) -> IntArray:
        return np.cumsum(self._is_business).astype(np.int64)

    def _offset(self, day: IntArray | int) -> IntArray:
        arr = np.asarray(day, dtype=np.int64)
        if arr.size and (arr.min() < _RANGE_START or arr.max() > _RANGE_END):
            raise ConventionError("date outside the supported calendar range 1950-2150")
        return arr - _RANGE_START

    def is_business_day(self, day: int) -> bool:
        return bool(self._is_business[self._offset(day)])

    def adjust_vec(self, days: IntArray, bdc: str) -> IntArray:
        """Vectorised business-day adjustment of day numbers."""
        days = np.asarray(days, dtype=np.int64)
        if bdc == "unadjusted":
            return days.copy()
        off = self._offset(days)
        if bdc == "following":
            return self._next_business[off]
        if bdc == "preceding":
            return self._prev_business[off]
        if bdc == "modified_following":
            fwd = self._next_business[off]
            _, m_in, _ = ymd(days)
            _, m_out, _ = ymd(fwd)
            back = self._prev_business[off]
            return np.where(m_in == m_out, fwd, back)
        raise ConventionError(f"unknown business day convention {bdc!r}")

    @cached_property
    def _next_list(self) -> list[int]:
        return [int(v) for v in self._next_business]

    @cached_property
    def _prev_list(self) -> list[int]:
        return [int(v) for v in self._prev_business]

    def adjust(self, day: int, bdc: str) -> int:
        """Scalar adjustment; same result as :meth:`adjust_vec` without array overhead
        (schedule generation calls this hundreds of thousands of times)."""
        day = int(day)
        if bdc == "unadjusted":
            return day
        if not _RANGE_START <= day <= _RANGE_END:
            raise ConventionError("date outside the supported calendar range 1950-2150")
        off = day - _RANGE_START
        if bdc == "following":
            return self._next_list[off]
        if bdc == "preceding":
            return self._prev_list[off]
        if bdc == "modified_following":
            fwd = self._next_list[off]
            if from_days(fwd).month == from_days(day).month:
                return fwd
            return self._prev_list[off]
        raise ConventionError(f"unknown business day convention {bdc!r}")

    def adjust_date(self, d: dt.date, bdc: str) -> dt.date:
        return from_days(self.adjust(to_days(d), bdc))

    def advance_vec(self, days: IntArray, n: int) -> IntArray:
        """Move ``n`` business days forward (n > 0) or back (n < 0); n = 0 rolls forward."""
        days = np.asarray(days, dtype=np.int64)
        if n == 0:
            return self.adjust_vec(days, "following")
        ordinal = self._business_ordinal
        off = self._offset(days)
        # ordinal[i] counts business days in [start, i]; target ordinal is current +- n.
        base = ordinal[off] if n > 0 else ordinal[off] - self._is_business[off].astype(np.int64)
        target = base + n + (0 if n > 0 else 1)
        pos = np.searchsorted(ordinal, target, side="left")
        if pos.size and pos.max() >= len(ordinal):
            raise ConventionError("advance moves outside the supported calendar range")
        return pos.astype(np.int64) + _RANGE_START

    def advance(self, day: int, n: int) -> int:
        return int(self.advance_vec(np.array([day]), n)[0])

    def business_days_between(self, start: int, end: int) -> int:
        """Number of business days in ``(start, end]``."""
        ordinal = self._business_ordinal
        return int(ordinal[self._offset(end)] - ordinal[self._offset(start)])

    def is_end_of_month(self, day: int) -> bool:
        """True when the next business day falls in a later month (business month end)."""
        nxt = self.adjust(day + 1, "following")
        return bool(ymd(np.array([nxt]))[1][0] != ymd(np.array([day]))[1][0])

    def end_of_month(self, day: int) -> int:
        """Last business day of the month containing ``day``."""
        d = from_days(day)
        last = to_days(d.replace(day=days_in_month(d.year, d.month)))
        return self.adjust(last, "preceding")


def load_calendar(path: str | Path, weekend_days: list[int]) -> BusinessCalendar:
    """Load a holiday CSV with a ``date`` column; lines starting with '#' are comments."""
    file = Path(path)
    if not file.is_file():
        raise DataError(f"holiday calendar file not found: {file}")
    holidays: set[int] = set()
    header_seen = False
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first = line.split(",")[0].strip()
        if not header_seen:
            header_seen = True
            if first.lower() == "date":
                continue
        try:
            holidays.add(to_days(dt.date.fromisoformat(first)))
        except ValueError as exc:
            raise DataError(f"bad holiday date {first!r} in {file}") from exc
    if any(d not in range(7) for d in weekend_days):
        raise DataError("weekend_days must be integers 0 (Monday) .. 6 (Sunday)")
    return BusinessCalendar(frozenset(weekend_days), frozenset(holidays), name=file.stem)
