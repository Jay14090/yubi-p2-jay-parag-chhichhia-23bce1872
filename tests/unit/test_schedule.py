from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.core.dates import from_days
from lantern.core.errors import ConventionError
from lantern.pricing.schedule import generate_schedule
from tests.strategies import BDCS, sample_calendar


def dates_of(sched) -> list[dt.date]:  # type: ignore[no-untyped-def]
    return [from_days(x) for x in sched.dates]


def test_regular_semiannual_schedule() -> None:
    cal = sample_calendar()
    s = generate_schedule(
        dt.date(2024, 3, 15), dt.date(2026, 3, 15), 2, cal, "unadjusted", "unadjusted", False
    )
    assert dates_of(s) == [
        dt.date(2024, 3, 15),
        dt.date(2024, 9, 15),
        dt.date(2025, 3, 15),
        dt.date(2025, 9, 15),
        dt.date(2026, 3, 15),
    ]
    assert all(s.is_regular)


def test_generated_backward_short_first_stub() -> None:
    """A schedule generated forward would put the stub last; ours must put it first."""
    cal = sample_calendar()
    s = generate_schedule(
        dt.date(2024, 5, 1), dt.date(2026, 3, 15), 2, cal, "unadjusted", "unadjusted", False
    )
    assert dates_of(s)[:2] == [dt.date(2024, 5, 1), dt.date(2024, 9, 15)]
    assert s.is_regular == (False, True, True, True)


def test_adjustment_and_maturity_convention() -> None:
    cal = sample_calendar()
    # 2026-08-15 is a Saturday and a holiday in the sample calendar.
    s = generate_schedule(
        dt.date(2024, 8, 15), dt.date(2026, 8, 15), 1, cal, "following", "preceding", False
    )
    assert dates_of(s) == [dt.date(2024, 8, 16), dt.date(2025, 8, 18), dt.date(2026, 8, 14)]


def test_end_of_month_rule() -> None:
    cal = sample_calendar()
    s = generate_schedule(
        dt.date(2025, 2, 28), dt.date(2026, 2, 28), 4, cal, "unadjusted", "unadjusted", True
    )
    assert dates_of(s) == [
        dt.date(2025, 2, 28),
        dt.date(2025, 5, 31),
        dt.date(2025, 8, 31),
        dt.date(2025, 11, 30),
        dt.date(2026, 2, 28),
    ]


def test_end_of_month_rule_adjusts_calendar_month_ends() -> None:
    """Maturity on a business month end (Friday 2027-01-29): intermediate dates go to the
    calendar month end and are then rolled with the convention (QuantLib 1.44 behaviour)."""
    cal = sample_calendar()
    s = generate_schedule(
        dt.date(2026, 1, 10), dt.date(2027, 1, 29), 4, cal, "following", "following", True
    )
    assert dates_of(s) == [
        dt.date(2026, 1, 12),
        dt.date(2026, 2, 2),
        dt.date(2026, 4, 30),
        dt.date(2026, 7, 31),
        dt.date(2026, 11, 2),
        dt.date(2027, 1, 29),
    ]


def test_invalid_inputs() -> None:
    cal = sample_calendar()
    with pytest.raises(ConventionError):
        generate_schedule(
            dt.date(2026, 1, 1), dt.date(2025, 1, 1), 2, cal, "following", "following", False
        )
    with pytest.raises(ConventionError):
        generate_schedule(
            dt.date(2025, 1, 1), dt.date(2026, 1, 1), 3, cal, "following", "following", False
        )


@settings(max_examples=300)
@given(
    st.dates(dt.date(2015, 1, 1), dt.date(2040, 12, 31)),
    st.integers(30, 365 * 15),
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(BDCS),
    st.booleans(),
)
def test_schedule_properties(start: dt.date, days: int, freq: int, bdc: str, eom: bool) -> None:
    cal = sample_calendar()
    end = start + dt.timedelta(days=days)
    s = generate_schedule(start, end, freq, cal, bdc, bdc, eom)
    assert list(s.dates) == sorted(set(s.dates))
    assert len(s.is_regular) == len(s.dates) - 1
    if bdc != "unadjusted":
        assert all(cal.is_business_day(x) for x in s.dates)
