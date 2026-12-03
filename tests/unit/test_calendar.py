from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from lantern.calendar.business import BusinessCalendar, load_calendar
from lantern.core.dates import to_days
from lantern.core.errors import ConventionError, DataError


@pytest.fixture(scope="module")
def cal() -> BusinessCalendar:
    hol = {to_days(dt.date(2026, 1, 26)), to_days(dt.date(2026, 8, 31))}
    return BusinessCalendar(frozenset({5, 6}), frozenset(hol))


def d(y: int, m: int, day: int) -> int:
    return to_days(dt.date(y, m, day))


def test_weekends_and_holidays(cal: BusinessCalendar) -> None:
    assert not cal.is_business_day(d(2026, 1, 24))  # Saturday
    assert not cal.is_business_day(d(2026, 1, 26))  # holiday Monday
    assert cal.is_business_day(d(2026, 1, 27))


def test_following_and_preceding(cal: BusinessCalendar) -> None:
    assert cal.adjust(d(2026, 1, 24), "following") == d(2026, 1, 27)
    assert cal.adjust(d(2026, 1, 26), "preceding") == d(2026, 1, 23)
    assert cal.adjust(d(2026, 1, 24), "unadjusted") == d(2026, 1, 24)


def test_modified_following_rolls_back_across_month_end(cal: BusinessCalendar) -> None:
    # 2026-08-29/30 are a weekend and 08-31 is a holiday: following lands in September.
    assert cal.adjust(d(2026, 8, 29), "following") == d(2026, 9, 1)
    assert cal.adjust(d(2026, 8, 29), "modified_following") == d(2026, 8, 28)


def test_advance(cal: BusinessCalendar) -> None:
    assert cal.advance(d(2026, 1, 23), 1) == d(2026, 1, 27)
    assert cal.advance(d(2026, 1, 27), -1) == d(2026, 1, 23)
    assert cal.advance(d(2026, 1, 24), 0) == d(2026, 1, 27)
    assert cal.advance(d(2026, 1, 22), 3) == d(2026, 1, 28)


def test_vectorised_matches_scalar(cal: BusinessCalendar) -> None:
    days = np.arange(d(2025, 12, 1), d(2027, 2, 1))
    for bdc in ("following", "preceding", "modified_following", "unadjusted"):
        vec = cal.adjust_vec(days, bdc)
        assert all(cal.adjust(int(x), bdc) == int(v) for x, v in zip(days, vec, strict=True))
        assert all(cal.is_business_day(int(v)) for v in vec) or bdc == "unadjusted"


def test_end_of_month(cal: BusinessCalendar) -> None:
    assert cal.end_of_month(d(2026, 8, 10)) == d(2026, 8, 28)
    assert cal.is_end_of_month(d(2026, 8, 28))
    assert not cal.is_end_of_month(d(2026, 8, 27))


def test_unknown_convention(cal: BusinessCalendar) -> None:
    with pytest.raises(ConventionError):
        cal.adjust(d(2026, 1, 1), "nearest")


def test_out_of_range(cal: BusinessCalendar) -> None:
    with pytest.raises(ConventionError):
        cal.adjust(d(2200, 1, 1), "following")


def test_load_sample_calendar(root) -> None:  # type: ignore[no-untyped-def]
    cal = load_calendar(root / "data/calendars/in_sample_holidays.csv", [5, 6])
    assert not cal.is_business_day(d(2026, 8, 14) + 1)  # 15 August
    assert len(cal.holidays) > 100


def test_load_calendar_rejects_bad_rows(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "cal.csv"
    path.write_text("date,name\n2026-13-01,bad\n")
    with pytest.raises(DataError):
        load_calendar(path, [5, 6])
    with pytest.raises(DataError):
        load_calendar(tmp_path / "missing.csv", [5, 6])
