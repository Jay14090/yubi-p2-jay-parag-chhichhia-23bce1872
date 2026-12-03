from __future__ import annotations

import datetime as dt

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from lantern.core.dates import add_months, from_days, month_length, parse_date, to_days, ymd

dates = st.dates(min_value=dt.date(1950, 1, 1), max_value=dt.date(2150, 12, 31))


@given(dates)
def test_day_number_roundtrip(d: dt.date) -> None:
    assert from_days(to_days(d)) == d


@given(st.lists(dates, min_size=1, max_size=50))
def test_vectorised_ymd_matches_python(ds: list[dt.date]) -> None:
    y, m, d = ymd(np.array([to_days(x) for x in ds]))
    assert list(zip(y.tolist(), m.tolist(), d.tolist(), strict=True)) == [
        (x.year, x.month, x.day) for x in ds
    ]


def test_month_length_leap_years() -> None:
    days = np.array(
        [
            to_days(dt.date(2024, 2, 10)),
            to_days(dt.date(2023, 2, 10)),
            to_days(dt.date(2100, 2, 1)),
            to_days(dt.date(2000, 2, 1)),
        ]
    )
    assert month_length(days).tolist() == [29, 28, 28, 29]


def test_add_months_clamps_and_eom() -> None:
    assert add_months(dt.date(2024, 1, 31), 1) == dt.date(2024, 2, 29)
    assert add_months(dt.date(2023, 1, 31), 1) == dt.date(2023, 2, 28)
    assert add_months(dt.date(2024, 2, 29), -12) == dt.date(2023, 2, 28)
    assert add_months(dt.date(2023, 2, 28), 1, end_of_month=True) == dt.date(2023, 3, 31)
    assert add_months(dt.date(2023, 2, 28), 1, end_of_month=False) == dt.date(2023, 3, 28)


def test_parse_date_formats() -> None:
    target = dt.date(2026, 6, 30)
    for text in ("2026-06-30", "30-06-2026", "30/06/2026", "30-Jun-2026", "20260630"):
        assert parse_date(text) == target
    assert parse_date(dt.datetime(2026, 6, 30, 15, 0)) == target
