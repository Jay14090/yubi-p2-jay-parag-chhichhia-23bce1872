"""Record-level data contracts (pydantic v2, strict).

Bulk data moves through the pipeline as columnar frames for speed; these models define the
contract each row must satisfy and are used directly for single-record paths (API requests,
valuation outputs, bond master validation).
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lantern.core.config import BdcName, DayCountName

Frequency = Literal[0, 1, 2, 4, 12]
CouponType = Literal["fixed", "zero", "step"]
Seniority = Literal["senior", "subordinated"]
ConfidenceGrade = Literal["A", "B", "C", "D"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class AmortizationStep(_Record):
    """Principal repaid on ``date`` as a fraction of original face value."""

    date: dt.date
    fraction: float = Field(gt=0, le=1)


class CouponStep(_Record):
    """Coupon rate in force for accrual periods starting on or after ``date``."""

    date: dt.date
    rate: float = Field(ge=0, lt=1)


class OptionDate(_Record):
    date: dt.date
    price: float = Field(gt=0)


class BondStatic(_Record):
    isin: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    issuer_name: str
    sector: str = Field(min_length=1)
    rating: str
    rating_outlook: str | None = None
    coupon_rate: float = Field(ge=0, lt=1)
    coupon_type: CouponType
    frequency: Frequency
    day_count: DayCountName
    bdc: BdcName
    issue_date: dt.date
    maturity_date: dt.date
    face_value: float = Field(gt=0)
    amortization_schedule: tuple[AmortizationStep, ...] | None = None
    step_schedule: tuple[CouponStep, ...] | None = None
    seniority: Seniority
    secured: bool
    issue_size_cr: float = Field(gt=0)
    call_schedule: tuple[OptionDate, ...] | None = None
    put_schedule: tuple[OptionDate, ...] | None = None
    currency: str = "INR"

    @model_validator(mode="after")
    def _consistent(self) -> BondStatic:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if self.coupon_type == "zero" and (self.frequency != 0 or self.coupon_rate != 0):
            raise ValueError("zero-coupon bonds need frequency 0 and coupon_rate 0")
        if self.coupon_type != "zero" and self.frequency == 0:
            raise ValueError("coupon-bearing bonds need a positive frequency")
        if self.coupon_type == "step" and not self.step_schedule:
            raise ValueError("step-coupon bonds need a step_schedule")
        if self.amortization_schedule:
            total = sum(s.fraction for s in self.amortization_schedule)
            if not math.isclose(total, 1.0, abs_tol=1e-9):
                raise ValueError(f"amortization fractions must sum to 1, got {total}")
            dates = [s.date for s in self.amortization_schedule]
            if dates != sorted(dates) or len(set(dates)) != len(dates):
                raise ValueError("amortization dates must be strictly increasing")
            if dates[-1] != self.maturity_date:
                raise ValueError("final amortization date must equal maturity_date")
        return self


class Trade(_Record):
    isin: str = Field(min_length=1)
    ts: dt.datetime
    price: float | None = Field(default=None, gt=0)
    yield_: float | None = Field(default=None, alias="yield")
    notional: float = Field(gt=0)
    venue: str | None = None
    trade_type: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, populate_by_name=True)

    @field_validator("ts")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        if v.tzinfo is None:
            raise ValueError("trade timestamps must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _has_price_or_yield(self) -> Trade:
        if self.price is None and self.yield_ is None:
            raise ValueError("a trade needs a price, a yield, or both")
        return self


class CurveQuote(_Record):
    date: dt.date
    tenor_years: float = Field(gt=0, le=50)
    yield_: float = Field(alias="yield")

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, populate_by_name=True)


class RatingAction(_Record):
    issuer_id: str
    date: dt.date
    old_rating: str
    new_rating: str
    agency: str


class Interval(_Record):
    level: float = Field(gt=0, lt=1)
    lower: float
    upper: float

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("interval bounds must be finite")
        if self.lower > self.upper:
            raise ValueError("interval lower bound exceeds upper bound")
        return self


class Comparable(_Record):
    isin: str
    trade_date: dt.date
    spread_bps: float
    weight: float = Field(ge=0, le=1)
    relation: Literal["own", "issuer", "sector", "market"]


class Drivers(_Record):
    market_bps: float
    sector_bps: float
    issuer_bps: float
    bond_ml_bps: float
    comparables: tuple[Comparable, ...]


class Valuation(_Record):
    isin: str
    as_of: dt.date
    clean_price: float
    dirty_price: float
    accrued: float
    ytm: float
    spread_bps: float
    z_spread_bps: float
    price_intervals: tuple[Interval, ...]
    yield_intervals: tuple[Interval, ...]
    spread_intervals: tuple[Interval, ...]
    std_bps: float = Field(ge=0)
    confidence_grade: ConfidenceGrade
    staleness_days: int | None
    effective_observations: float = Field(ge=0)
    drivers: Drivers
    method_flags: tuple[str, ...]
    model_version: str
    config_hash: str

    @model_validator(mode="after")
    def _finite(self) -> Valuation:
        for name in ("clean_price", "dirty_price", "accrued", "ytm", "spread_bps", "z_spread_bps"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} is not finite")
        return self
