"""Fuzzed ingestion: random garbage in any cell of any table never crashes the loader with
an untyped error and never lets a non-finite value into the accepted market (INV-14)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lantern.core.config import load_config
from lantern.core.errors import LanternError
from lantern.ingest.adapters import load_market

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "config" / "default.yaml")
GARBAGE = st.sampled_from(
    [
        "",
        "nan",
        "NaN",
        "inf",
        "-inf",
        "-1",
        "0",
        "1e308",
        "abc",
        "2026-02-30",
        "31/31/2025",
        "AAA",
        "D",
        "None",
        "  ",
        "1,00,000",
        "9" * 40,
        "-0.0",
        "INE000000000",
        "\u00a0",
        "NULL",
    ]
)


def _small(tmp: Path) -> Path:
    d = tmp / "data"
    shutil.copytree(ROOT / "data" / "sample", d)
    bonds = pd.read_csv(d / "bonds.csv", dtype=str).head(40)
    bonds.to_csv(d / "bonds.csv", index=False)
    trades = pd.read_csv(d / "trades.csv", dtype=str)
    trades[trades["isin"].isin(bonds["isin"])].head(400).to_csv(d / "trades.csv", index=False)
    return d


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(
    table=st.sampled_from(["bonds", "trades", "ratings", "curve"]),
    hits=st.lists(
        st.tuples(st.integers(0, 10_000), st.integers(0, 50), GARBAGE), min_size=1, max_size=12
    ),
)
def test_garbage_cells_are_quarantined_or_rejected(
    table: str, hits: list[tuple[int, int, str]]
) -> None:
    with tempfile.TemporaryDirectory(prefix="fuzz-") as tmp:
        _check(_small(Path(tmp)), table, hits)


def _check(d: Path, table: str, hits: list[tuple[int, int, str]]) -> None:
    frame = pd.read_csv(d / f"{table}.csv", dtype=str, keep_default_na=False)
    for row, col, value in hits:
        frame.iat[row % len(frame), col % frame.shape[1]] = value
    frame.to_csv(d / f"{table}.csv", index=False)
    try:
        ingest = load_market(d, CFG)
    except LanternError:
        return
    trades = ingest.market.trades
    for col in trades.select_dtypes(include=[np.number]).columns:
        assert np.isfinite(trades[col].to_numpy(dtype=float)).all(), col
    assert (trades["price"] > 0).all()
    assert trades["isin"].isin(ingest.market.bonds.index).all()
