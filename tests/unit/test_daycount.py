from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from lantern.core.dates import to_days
from lantern.core.errors import ConventionError
from lantern.pricing.daycount import (
    ACT_360,
    ACT_365F,
    ACT_ACT_ICMA,
    THIRTY_360,
    THIRTY_E_360,
    day_count_code,
    year_fraction,
    year_fraction_date,
    year_fraction_vec,
)


def yf(
    name: str, a: dt.date, b: dt.date, rs: dt.date | None = None, re: dt.date | None = None
) -> float:
    return year_fraction_date(name, a, b, rs, re)


def test_actual_conventions() -> None:
    a, b = dt.date(2024, 1, 1), dt.date(2025, 1, 1)  # 366 days, leap year
    assert yf("ACT/365F", a, b) == pytest.approx(366 / 365, abs=1e-15)
    assert yf("ACT/360", a, b) == pytest.approx(366 / 360, abs=1e-15)


def test_thirty_360_bond_basis_vs_european() -> None:
    # Day 31 at the end is kept under bond basis when the start day is below 30.
    assert yf("30/360", dt.date(2026, 1, 15), dt.date(2026, 3, 31)) == pytest.approx(76 / 360)
    assert yf("30E/360", dt.date(2026, 1, 15), dt.date(2026, 3, 31)) == pytest.approx(75 / 360)
    # Both cap the end day when the start day is the 30th or 31st.
    assert yf("30/360", dt.date(2026, 1, 31), dt.date(2026, 3, 31)) == pytest.approx(60 / 360)
    # February end is not adjusted by either basis.
    assert yf("30/360", dt.date(2026, 1, 31), dt.date(2026, 2, 28)) == pytest.approx(28 / 360)


def test_icma_regular_period_is_exactly_one_over_frequency() -> None:
    s, e = dt.date(2025, 9, 15), dt.date(2026, 3, 15)
    assert yf("ACT/ACT-ICMA", s, e, s, e) == 0.5
    assert yf("ACT/ACT-ICMA", s, dt.date(2025, 12, 15), s, e) == pytest.approx(0.5 * 91 / 181)


def test_icma_leap_year_annual_period() -> None:
    s, e = dt.date(2024, 2, 29), dt.date(2025, 2, 28)
    assert yf("ACT/ACT-ICMA", s, e, s, e) == 1.0
    mid = dt.date(2024, 8, 29)
    assert yf("ACT/ACT-ICMA", s, mid, s, e) == pytest.approx((mid - s).days / 365)


def test_icma_multi_period_span_counts_whole_periods() -> None:
    rs, re = dt.date(2025, 6, 30), dt.date(2026, 6, 30)
    value = yf("ACT/ACT-ICMA", dt.date(2025, 12, 31), dt.date(2028, 6, 30), rs, re)
    assert value == pytest.approx(181 / 365 + 2.0)


def test_icma_long_first_period() -> None:
    rs, re = dt.date(2026, 3, 1), dt.date(2027, 3, 1)
    value = yf("ACT/ACT-ICMA", dt.date(2025, 9, 1), dt.date(2026, 9, 1), rs, re)
    assert value == pytest.approx(181 / 365 + 184 / 365)


def test_icma_invalid_reference_raises() -> None:
    with pytest.raises(ConventionError):
        year_fraction(ACT_ACT_ICMA, 10, 20, 5, 5)


def test_unknown_names() -> None:
    with pytest.raises(ConventionError):
        day_count_code("ACT/366")
    with pytest.raises(ConventionError):
        year_fraction(99, 0, 1)


def test_negative_order_is_antisymmetric() -> None:
    a, b = to_days(dt.date(2026, 1, 1)), to_days(dt.date(2026, 4, 1))
    assert year_fraction(ACT_ACT_ICMA, b, a, a, b) == -year_fraction(ACT_ACT_ICMA, a, b, a, b)


dates = st.dates(min_value=dt.date(2000, 1, 1), max_value=dt.date(2060, 12, 31))


@given(dates, st.integers(0, 400), st.integers(0, 400))
def test_vectorised_matches_scalar(start: dt.date, a: int, b: int) -> None:
    d1 = to_days(start) + min(a, b)
    d2 = to_days(start) + max(a, b)
    rs, re = to_days(start), to_days(start) + 400
    codes = np.array([ACT_365F, ACT_360, THIRTY_360, THIRTY_E_360, ACT_ACT_ICMA])
    n = len(codes)
    vec = year_fraction_vec(
        codes, np.full(n, d1), np.full(n, d2), np.full(n, rs), np.full(n, re), np.full(n, 13 / 12)
    )
    for code, v in zip(codes, vec, strict=True):
        expected = year_fraction(int(code), d1, d2, rs, re)
        assert v == pytest.approx(expected, abs=1e-14)
