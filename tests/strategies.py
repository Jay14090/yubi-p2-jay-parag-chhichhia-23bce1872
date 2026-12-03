"""Shared Hypothesis strategies and fixtures for bond generation."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import strategies as st

from lantern.calendar.business import BusinessCalendar, load_calendar
from lantern.core.dates import add_months, to_days
from lantern.core.ratings import RatingScale
from lantern.model.structure import FactorStructure
from lantern.pricing.cashflows import BondTerms

ROOT = Path(__file__).resolve().parents[1]
DAY_COUNTS = ["ACT/ACT-ICMA", "ACT/365F", "ACT/360", "30/360", "30E/360"]
BDCS = ["following", "modified_following", "preceding", "unadjusted"]


@lru_cache(maxsize=1)
def sample_calendar() -> BusinessCalendar:
    return load_calendar(ROOT / "data/calendars/in_sample_holidays.csv", [5, 6])


@st.composite
def bond_terms(draw: st.DrawFn, zero: bool | None = None) -> BondTerms:
    """Fixed-coupon or zero-coupon bullet bonds with an optional short first stub."""
    is_zero = draw(st.booleans()) if zero is None else zero
    maturity = draw(st.dates(dt.date(2027, 1, 1), dt.date(2055, 12, 31)))
    freq = 0 if is_zero else draw(st.sampled_from([1, 2, 4, 12]))
    months = 12 if is_zero else 12 // freq
    periods = draw(st.integers(1, min(40, 180 // months)))
    issue = add_months(maturity, -periods * months)
    issue = issue + dt.timedelta(days=draw(st.integers(0, max(0, months * 30 - 20))))
    if issue >= maturity:
        issue = maturity - dt.timedelta(days=20)
    return BondTerms(
        isin="TEST",
        coupon_rate=0.0 if is_zero else draw(st.floats(0.0, 0.2)),
        frequency=freq,
        day_count=draw(st.sampled_from(DAY_COUNTS)),
        bdc=draw(st.sampled_from(BDCS)),
        issue_date=issue,
        maturity_date=maturity,
        zero_compounding=draw(st.sampled_from([1, 2])) if is_zero else 1,
    )


def tiny_structure(
    cfg,
    n_issuers: int = 2,
    bonds_per_issuer: int = 2,
    nodes=(5.0,),
    sectors: tuple[str, ...] = ("S0",),
    rating: int = 2,
):
    """A small factor structure: bonds of ``n_issuers`` issuers, all maturing in 2040."""
    rows = []
    for i in range(n_issuers):
        for j in range(bonds_per_issuer):
            rows.append(
                {
                    "issuer_id": f"I{i}",
                    "sector": sectors[i % len(sectors)],
                    "rating_ordinal": rating,
                    "isin": f"B{i}{j}",
                }
            )
    bonds = pd.DataFrame(rows).set_index("isin")
    scale = RatingScale.from_config(cfg.ratings)
    maturity = np.full(len(bonds), to_days(dt.date(2040, 1, 1)), dtype=np.int64)
    return FactorStructure.build(bonds, maturity, scale, list(nodes)), scale
