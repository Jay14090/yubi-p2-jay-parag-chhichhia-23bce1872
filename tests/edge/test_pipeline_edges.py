"""Edge conditions for the whole inference path: a market gone quiet, and an issuer that
is alone in its sector with a single bond."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from lantern.core.config import LanternConfig
from lantern.core.dates import from_days
from lantern.ingest.adapters import load_market
from lantern.valuation import value_as_of


def _width(frame: pd.DataFrame) -> pd.Series:
    return frame["spread_hi_90"] - frame["spread_lo_90"]


def test_thirty_days_without_trades(small_market: Path, small_cfg: LanternConfig) -> None:
    """No trade anywhere for 30 days: every bond is still valued and finite, and intervals
    widen (INV-7). A few may narrow slightly because 30 days of maturity roll-down shorten
    the tenor and duration; that is a change in the bond, not in information."""
    ingest = load_market(small_market / "data", small_cfg)
    last = int(ingest.market.trades["day"].max())
    before = value_as_of(ingest, small_cfg, last).set_index("isin")
    after = value_as_of(ingest, small_cfg, last + 30).set_index("isin")
    common = before.index.intersection(after.index)
    assert len(common) > 0
    numeric = after.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    change = _width(after.loc[common]) - _width(before.loc[common])
    assert change.median() > 0
    assert (change >= -1e-6).mean() >= 0.95
    assert change.min() > -0.25 * _width(before.loc[common]).median()


def test_single_bond_issuer_alone_in_its_sector(
    tmp_path: Path, small_market: Path, small_cfg: LanternConfig
) -> None:
    """A new issuer with one bond in a new sector gets a finite valuation from the rating
    and tenor factors, flagged as a matrix fallback, with a wider band than its twin."""
    d = tmp_path / "data"
    shutil.copytree(small_market / "data", d)
    bonds = pd.read_csv(d / "bonds.csv", dtype=str)
    trades = pd.read_csv(d / "trades.csv", dtype=str)
    ingest = load_market(d, small_cfg)
    last = int(ingest.market.trades["day"].max())
    alive = pd.to_datetime(bonds["maturity_date"]).dt.date > from_days(last + 30)
    twin = bonds[alive & bonds["isin"].isin(trades["isin"])].iloc[0].copy()
    twin_isin = twin["isin"]
    twin["isin"], twin["issuer_id"], twin["sector"] = "INE999Z01001", "ISSNEW", "Space"
    pd.concat([bonds, twin.to_frame().T]).to_csv(d / "bonds.csv", index=False)
    frame = value_as_of(load_market(d, small_cfg), small_cfg, last).set_index("isin")
    new, old = frame.loc["INE999Z01001"], frame.loc[twin_isin]
    assert np.isfinite(float(new["clean_price"]))
    assert "rating_matrix_fallback" in new["method_flags"]
    assert new["spread_hi_90"] - new["spread_lo_90"] > old["spread_hi_90"] - old["spread_lo_90"]
