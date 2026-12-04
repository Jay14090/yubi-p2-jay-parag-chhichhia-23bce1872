"""Seeded random bond universes for pricing parity and speed benchmarks."""

from __future__ import annotations

import datetime as dt

import numpy as np

from lantern.core.dates import add_months, from_days, to_days
from lantern.pricing.cashflows import BondTerms

DAY_COUNTS = ("ACT/ACT-ICMA", "ACT/365F", "ACT/360", "30/360", "30E/360")
BDCS = ("following", "modified_following", "preceding", "unadjusted")


def random_bond_terms(rng: np.random.Generator, n: int) -> tuple[list[BondTerms], list[float]]:
    """``n`` random fixed-coupon (90%) and zero-coupon (10%) bonds with yields in [0, 20%]:
    every day count and business-day convention, frequencies 1/2/4/12, maturities to 2052
    and irregular first periods."""
    terms, yields = [], []
    for i in range(n):
        zero = rng.random() < 0.1
        freq = 0 if zero else int(rng.choice([1, 2, 4, 12]))
        months = 12 if zero else 12 // freq
        maturity = from_days(to_days(dt.date(2027, 1, 1)) + int(rng.integers(0, 365 * 25)))
        periods = int(rng.integers(1, max(2, 180 // months)))
        issue = add_months(maturity, -periods * months) + dt.timedelta(
            days=int(rng.integers(0, 25))
        )
        terms.append(
            BondTerms(
                f"B{i}",
                0.0 if zero else float(rng.uniform(0, 0.15)),
                freq,
                str(rng.choice(DAY_COUNTS)),
                str(rng.choice(BDCS)),
                issue,
                maturity,
                zero_compounding=1,
            )
        )
        yields.append(float(rng.uniform(0.0, 0.2)))
    return terms, yields
