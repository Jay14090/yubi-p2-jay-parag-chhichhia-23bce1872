"""Day count conventions.

Scalar functions mirror the definitions in QuantLib (which is used as an independent oracle
in ``tests/oracle``). Day numbers are integers (days since 1970-01-01).

Conventions, for a fraction from ``d1`` to ``d2``:

* ACT/365F: ``(d2 - d1) / 365``.
* ACT/360: ``(d2 - d1) / 360``.
* 30/360 (bond basis): ``[360 (y2-y1) + 30 (m2-m1) + (D2-D1)] / 360`` with ``D1 = min(d1, 30)``
  and ``D2 = 30`` when ``d2 = 31`` and ``D1 >= 30``.
* 30E/360 (Eurobond basis): as above with both days capped at 30.
* ACT/ACT (ICMA): within a reference coupon period ``[R1, R2]`` of nominal length
  ``months / 12`` years, ``(months / 12) * (d2 - d1) / (R2 - R1)``; spans of several periods add
  whole periods (ICMA Rule 251).
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from lantern.core.dates import add_months, from_days, to_days, ymd
from lantern.core.errors import ConventionError

ACT_ACT_ICMA: Final = 0
ACT_365F: Final = 1
ACT_360: Final = 2
THIRTY_360: Final = 3
THIRTY_E_360: Final = 4

DAY_COUNT_CODES: Final[dict[str, int]] = {
    "ACT/ACT-ICMA": ACT_ACT_ICMA,
    "ACT/365F": ACT_365F,
    "ACT/360": ACT_360,
    "30/360": THIRTY_360,
    "30E/360": THIRTY_E_360,
}

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def day_count_code(name: str) -> int:
    try:
        return DAY_COUNT_CODES[name]
    except KeyError as exc:
        raise ConventionError(f"unsupported day count {name!r}") from exc


def _thirty_days(d1: int, d2: int, european: bool) -> int:
    a, b = from_days(d1), from_days(d2)
    dd1, dd2 = a.day, b.day
    if european:
        dd1, dd2 = min(dd1, 30), min(dd2, 30)
    else:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
    return 360 * (b.year - a.year) + 30 * (b.month - a.month) + (dd2 - dd1)


def icma_months(ref_start: int, ref_end: int) -> int:
    """Nominal length in months of a reference period, ``12 * days / 365`` rounded half up."""
    return math.floor(12 * (ref_end - ref_start) / 365 + 0.5)


def _icma(d1: int, d2: int, ref_start: int, ref_end: int) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -_icma(d2, d1, ref_start, ref_end)
    if not (ref_end > ref_start and ref_end > d1):
        raise ConventionError("invalid ACT/ACT ICMA reference period")
    months = icma_months(ref_start, ref_end)
    if months == 0:
        ref_start = d1
        ref_end = to_days(add_months(from_days(d1), 12))
        months = 12
    period = months / 12.0
    if d2 <= ref_end:
        if d1 >= ref_start:
            return period * (d2 - d1) / (ref_end - ref_start)
        previous = to_days(add_months(from_days(ref_start), -months))
        if d2 > ref_start:
            return _icma(d1, ref_start, previous, ref_start) + _icma(
                ref_start, d2, ref_start, ref_end
            )
        return _icma(d1, d2, previous, ref_start)
    if ref_start > d1:
        raise ConventionError("invalid dates: d1 < reference start < reference end < d2")
    total = _icma(d1, ref_end, ref_start, ref_end)
    end_date = from_days(ref_end)
    i = 0
    while True:
        new_start = to_days(add_months(end_date, months * i))
        new_end = to_days(add_months(end_date, months * (i + 1)))
        if d2 < new_end:
            break
        total += period
        i += 1
    return total + _icma(new_start, d2, new_start, new_end)


def year_fraction(
    code: int, d1: int, d2: int, ref_start: int | None = None, ref_end: int | None = None
) -> float:
    """Year fraction between two day numbers under a convention (scalar reference path)."""
    if code == ACT_365F:
        return (d2 - d1) / 365.0
    if code == ACT_360:
        return (d2 - d1) / 360.0
    if code == THIRTY_360:
        return _thirty_days(d1, d2, european=False) / 360.0
    if code == THIRTY_E_360:
        return _thirty_days(d1, d2, european=True) / 360.0
    if code == ACT_ACT_ICMA:
        rs = d1 if ref_start is None else ref_start
        re = d2 if ref_end is None else ref_end
        return _icma(d1, d2, rs, re)
    raise ConventionError(f"unknown day count code {code}")


def year_fraction_date(
    name: str,
    d1: dt.date,
    d2: dt.date,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
) -> float:
    """Convenience wrapper on calendar dates."""
    return year_fraction(
        day_count_code(name),
        to_days(d1),
        to_days(d2),
        None if ref_start is None else to_days(ref_start),
        None if ref_end is None else to_days(ref_end),
    )


def year_fraction_vec(
    codes: IntArray,
    d1: IntArray,
    d2: IntArray,
    ref_start: IntArray,
    ref_end: IntArray,
    period_years: FloatArray,
) -> FloatArray:
    """Vectorised year fraction.

    For ACT/ACT ICMA the caller guarantees ``ref_start <= d1 <= d2 <= ref_end`` (a fraction
    inside one reference period) and supplies the period's nominal length in years.
    """
    codes = np.asarray(codes)
    d1 = np.asarray(d1, dtype=np.int64)
    d2 = np.asarray(d2, dtype=np.int64)
    days = (d2 - d1).astype(np.float64)
    out = np.empty(days.shape, dtype=np.float64)

    mask = codes == ACT_365F
    out[mask] = days[mask] / 365.0
    mask = codes == ACT_360
    out[mask] = days[mask] / 360.0

    thirty = (codes == THIRTY_360) | (codes == THIRTY_E_360)
    if thirty.any():
        y1, m1, dd1 = ymd(d1[thirty])
        y2, m2, dd2 = ymd(d2[thirty])
        euro = codes[thirty] == THIRTY_E_360
        a = np.where(dd1 == 31, 30, dd1)
        b_bond = np.where((dd2 == 31) & (a >= 30), 30, dd2)
        b = np.where(euro, np.minimum(dd2, 30), b_bond)
        out[thirty] = (360 * (y2 - y1) + 30 * (m2 - m1) + (b - a)) / 360.0

    icma = codes == ACT_ACT_ICMA
    if icma.any():
        rs = np.asarray(ref_start, dtype=np.int64)[icma]
        re = np.asarray(ref_end, dtype=np.int64)[icma]
        out[icma] = np.asarray(period_years)[icma] * days[icma] / (re - rs)
    return out
