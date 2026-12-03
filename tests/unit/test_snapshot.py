from __future__ import annotations

import pandas as pd
import pytest

from lantern.core.errors import DataError, LookAheadError
from lantern.core.snapshot import MarketData


def _market() -> MarketData:
    bonds = pd.DataFrame({"isin": ["A", "B"], "issue_day": [0, 15]}).set_index("isin")
    trades = pd.DataFrame(
        {
            "isin": ["A", "A", "B"],
            "ts": pd.to_datetime([0, 1, 2]),
            "day": [10, 12, 20],
            "price": [100.0, 101.0, 99.0],
            "yld": [float("nan")] * 3,
            "notional": [1e7] * 3,
        }
    )
    curve = pd.DataFrame({"day": [10, 12, 20], "tenor_years": [1.0] * 3, "yld": [0.07] * 3})
    ratings = pd.DataFrame(
        {
            "day": [11],
            "issuer_id": ["I"],
            "old_rating": ["AA"],
            "new_rating": ["A"],
            "agency": ["X"],
        }
    )
    return MarketData(bonds=bonds, trades=trades, curve=curve, ratings=ratings)


def test_snapshot_never_returns_future_records() -> None:
    snap = _market().snapshot(12)
    assert snap.trades["day"].max() == 12
    assert len(snap.trades) == 2
    assert list(snap.bonds.index) == ["A"]
    assert len(snap.ratings) == 1


def test_snapshot_rejects_future_queries() -> None:
    snap = _market().snapshot(12)
    assert len(snap.trades_on(12)) == 1
    with pytest.raises(LookAheadError):
        snap.trades_on(13)
    with pytest.raises(LookAheadError):
        snap.curve_on(20)


def test_unsorted_frames_rejected() -> None:
    m = _market()
    with pytest.raises(DataError, match="sorted"):
        MarketData(bonds=m.bonds, trades=m.trades.iloc[::-1], curve=m.curve, ratings=m.ratings)
