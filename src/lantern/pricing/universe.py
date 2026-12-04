"""A bond universe: static data plus the flat cash flow table used for batch pricing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.calendar.business import BusinessCalendar
from lantern.core.config import LanternConfig
from lantern.pricing.cashflows import BondCashflows, BondTerms, build_cashflows
from lantern.pricing.engine import CashflowTable

IntArray = NDArray[np.int64]


def terms_from_row(row: Mapping[Any, Any], cfg: LanternConfig, isin: str) -> BondTerms:
    return BondTerms(
        isin=isin,
        coupon_rate=float(row["coupon_rate"]),
        frequency=int(row["frequency"]),
        day_count=str(row["day_count"]),
        bdc=str(row["bdc"]),
        issue_date=row["issue_date"],
        maturity_date=row["maturity_date"],
        amortization=tuple(row["amortization"]) if row["amortization"] else (),
        steps=tuple(row["steps"]) if row["steps"] else (),
        zero_compounding=cfg.conventions.zero_coupon_compounding,
    )


def bond_cashflows(
    row: Mapping[Any, Any], cfg: LanternConfig, calendar: BusinessCalendar, isin: str
) -> BondCashflows:
    return build_cashflows(
        terms_from_row(row, cfg, isin),
        calendar,
        cfg.conventions.maturity_bdc,
        cfg.conventions.end_of_month,
    )


@dataclass(frozen=True)
class Universe:
    """Bonds indexed 0..n-1 in ``bonds`` order, aligned with ``table``."""

    bonds: pd.DataFrame
    table: CashflowTable
    calendar: BusinessCalendar
    settlement_days: int

    @classmethod
    def build(
        cls,
        bonds: pd.DataFrame,
        cfg: LanternConfig,
        calendar: BusinessCalendar,
        cashflows: list[BondCashflows] | None = None,
    ) -> Universe:
        cfs = (
            cashflows
            if cashflows is not None
            else [
                bond_cashflows(row, cfg, calendar, str(isin))
                for isin, row in zip(bonds.index, bonds.to_dict("records"), strict=True)
            ]
        )
        return cls(
            bonds, CashflowTable.from_cashflows(cfs), calendar, cfg.conventions.settlement_days
        )

    @property
    def size(self) -> int:
        return len(self.bonds)

    def index_of(self, isins: pd.Series | list[str]) -> IntArray:
        pos = pd.Index(self.bonds.index).get_indexer(pd.Index(isins))
        return np.asarray(pos, dtype=np.int64)

    def settlement(self, days: IntArray) -> IntArray:
        return self.calendar.advance_vec(np.asarray(days, dtype=np.int64), self.settlement_days)

    def alive(self, day: int) -> NDArray[np.bool_]:
        """Bonds issued on or before ``day`` that still have flows after settlement."""
        settle = self.calendar.advance(day, self.settlement_days)
        return np.asarray(
            (self.bonds["issue_day"].to_numpy() <= day)
            & (self.table.first_day() <= settle)
            & (self.table.maturity() > settle)
        )
