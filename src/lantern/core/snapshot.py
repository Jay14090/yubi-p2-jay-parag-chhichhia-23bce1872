"""As-of data access.

All model inputs are obtained through :meth:`MarketData.snapshot`. A snapshot holds only
records dated on or before its as-of day; asking it for anything later raises
:class:`LookAheadError`. Days are local market dates (see ``run.timezone``) encoded as
integer day numbers, and "as of day d" means "after the close of day d".
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lantern.core.dates import to_days
from lantern.core.errors import DataError, LookAheadError

TRADE_COLUMNS = ("isin", "ts", "day", "price", "yld", "notional")
CURVE_COLUMNS = ("day", "tenor_years", "yld")
RATING_COLUMNS = ("day", "issuer_id", "old_rating", "new_rating", "agency")


def _require(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataError(f"{name} frame is missing columns {missing}")


@dataclass(frozen=True)
class MarketData:
    """Normalised market data, sorted by time. Construct through :mod:`lantern.ingest`."""

    bonds: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    ratings: pd.DataFrame

    def __post_init__(self) -> None:
        _require(self.trades, TRADE_COLUMNS, "trades")
        _require(self.curve, CURVE_COLUMNS, "curve")
        _require(self.ratings, RATING_COLUMNS, "ratings")
        if self.bonds.index.name != "isin" or not self.bonds.index.is_unique:
            raise DataError("bonds frame must be indexed by a unique 'isin'")
        for name, frame in (
            ("trades", self.trades),
            ("curve", self.curve),
            ("ratings", self.ratings),
        ):
            if not frame["day"].is_monotonic_increasing:
                raise DataError(f"{name} frame must be sorted by day")

    @property
    def first_day(self) -> int:
        days = [int(f["day"].iloc[0]) for f in (self.trades, self.curve) if len(f)]
        if not days:
            raise DataError("market data contains no trades and no curve quotes")
        return min(days)

    @property
    def last_day(self) -> int:
        days = [int(f["day"].iloc[-1]) for f in (self.trades, self.curve) if len(f)]
        if not days:
            raise DataError("market data contains no trades and no curve quotes")
        return max(days)

    def snapshot(self, as_of: dt.date | int) -> MarketSnapshot:
        """Everything known after the close of ``as_of``, and nothing later."""
        day = as_of if isinstance(as_of, int) else to_days(as_of)

        def upto(frame: pd.DataFrame) -> pd.DataFrame:
            end = int(np.searchsorted(frame["day"].to_numpy(), day, side="right"))
            return frame.iloc[:end]

        issued = self.bonds[self.bonds["issue_day"] <= day]
        return MarketSnapshot(
            as_of_day=day,
            bonds=issued,
            trades=upto(self.trades),
            curve=upto(self.curve),
            ratings=upto(self.ratings),
        )


@dataclass(frozen=True)
class MarketSnapshot:
    """Market data visible after the close of ``as_of_day``."""

    as_of_day: int
    bonds: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    ratings: pd.DataFrame

    def _check(self, day: int) -> None:
        if day > self.as_of_day:
            raise LookAheadError(
                f"requested data for day {day} from a snapshot as of day {self.as_of_day}"
            )

    def trades_on(self, day: int) -> pd.DataFrame:
        self._check(day)
        days = self.trades["day"].to_numpy()
        lo, hi = np.searchsorted(days, day, side="left"), np.searchsorted(days, day, side="right")
        return self.trades.iloc[lo:hi]

    def curve_on(self, day: int) -> pd.DataFrame:
        self._check(day)
        days = self.curve["day"].to_numpy()
        lo, hi = np.searchsorted(days, day, side="left"), np.searchsorted(days, day, side="right")
        return self.curve.iloc[lo:hi]

    def ratings_on(self, day: int) -> pd.DataFrame:
        self._check(day)
        days = self.ratings["day"].to_numpy()
        lo, hi = np.searchsorted(days, day, side="left"), np.searchsorted(days, day, side="right")
        return self.ratings.iloc[lo:hi]

    def curve_days(self) -> np.ndarray:
        return np.unique(self.curve["day"].to_numpy())
