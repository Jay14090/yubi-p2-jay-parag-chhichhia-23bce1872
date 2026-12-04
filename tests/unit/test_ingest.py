"""Hostile-input tests for ingestion: aliases, formats, derivations and quarantine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lantern.core.config import LanternConfig
from lantern.core.errors import DataError
from lantern.core.ratings import RatingScale
from lantern.ingest import load_market
from lantern.ingest.readers import canonical, normalise_columns

BONDS = pd.DataFrame(
    {
        "ISIN": [
            "INE001A07AA1",
            "INE001A07AB9",
            "INE002B08CC3",
            "INE003C07DD5",
            "INE004D07EE7",
            "INE001A07AA1",
            "INE005E07FF0",
        ],
        "Issuer": ["I1", "I1", "I2", "I3", "I4", "I1", "I5"],
        "Sector": ["NBFC", "NBFC", "PSU", "Infra", "NBFC", "NBFC", "Power"],
        "Credit Rating": ["CRISIL AAA", "AAA", "AA+", "A", "XYZ", "AAA", "AA"],
        "Coupon (%)": ["7.50", "8.10", "0", "9.25", "8.0", "7.5", "8.4"],
        "Issue Date": [
            "15-03-2023",
            "2023-06-01",
            "2024-01-10",
            "2022-09-30",
            "2023-01-01",
            "2023-03-15",
            "2027-01-01",
        ],
        "Maturity": [
            "15-03-2030",
            "2028-06-01",
            "2029-01-10",
            "2027-09-30",
            "2028-01-01",
            "2030-03-15",
            "2026-01-01",
        ],
        "frequency": [2, 1, 0, 1, 1, 2, 1],
        "unexpected_extra_column": list("abcdefg"),
    }
)


def write_dir(
    tmp: Path, fmt: str, trades: pd.DataFrame | None = None, bonds: pd.DataFrame = BONDS
) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    trades = (
        trades
        if trades is not None
        else pd.DataFrame(
            {
                "Security": [
                    "INE001A07AA1",
                    "INE001A07AB9",
                    "INE002B08CC3",
                    "INE001A07AA1",
                    "INE999Z99ZZ9",
                    "INE003C07DD5",
                    "INE001A07AB9",
                    "INE003C07DD5",
                ],
                "Trade Time": [
                    "2026-06-01 10:15",
                    "2026-06-01 11:00",
                    "2026-06-02 12:00",
                    "2026-06-03 09:30",
                    "2026-06-03 10:00",
                    "2026-06-04 10:00",
                    "2026-06-05 10:00",
                    "2028-01-01 10:00",
                ],
                "Price": ["99.50", "", "", "-5", "100", "100.2", "101.0", "100"],
                "YTM": ["", "7.9", "7.4", "", "", "", "45.0", ""],
                "Value": [
                    "50000000",
                    "2500000",
                    "100000000",
                    "10000000",
                    "1e7",
                    "2e7",
                    "1e7",
                    "1e7",
                ],
            }
        )
    )
    curve = pd.DataFrame(
        {
            "Date": ["2026-06-01"] * 3 + ["2026-06-02"] * 3,
            "Tenor": [1, 5, 10] * 2,
            "Yield": [6.5, 6.9, 7.1, 6.5, 6.9, np.nan],
        }
    )
    ratings = pd.DataFrame(
        {
            "isin": ["INE003C07DD5"],
            "date": ["2026-06-03"],
            "old_rating": ["A"],
            "new_rating": ["BBB+"],
            "agency": ["CRISIL"],
        }
    )
    for name, frame in (
        ("bonds", bonds),
        ("trades", trades),
        ("curve", curve),
        ("ratings", ratings),
    ):
        if fmt == "csv":
            frame.to_csv(tmp / f"{name}.csv", index=False)
        elif fmt == "parquet":
            frame.astype(str).to_parquet(tmp / f"{name}.parquet", index=False)
        else:
            with (tmp / f"{name}.jsonl").open("w") as fh:
                for rec in frame.astype(str).to_dict("records"):
                    fh.write(json.dumps(rec) + "\n")
    return tmp


def test_canonical_names() -> None:
    assert canonical("  Coupon (%) ") == "coupon_(%)"
    assert canonical("Trade-Time") == "tradetime"
    frame, origin = normalise_columns(
        pd.DataFrame(columns=["ISIN", "Coupon (%)", "Foo"]),
        {"isin": ["isin"], "coupon_rate": ["coupon_(%)"]},
    )
    assert list(frame.columns) == ["isin", "coupon_rate", "foo"]
    assert origin["coupon_rate"] == "Coupon (%)"


@pytest.mark.parametrize("fmt", ["csv", "parquet", "jsonl"])
def test_formats_give_identical_market(tmp_path: Path, cfg: LanternConfig, fmt: str) -> None:
    base = load_market(write_dir(tmp_path / "csv", "csv"), cfg)
    other = load_market(write_dir(tmp_path / fmt, fmt), cfg)
    pd.testing.assert_frame_equal(base.market.trades, other.market.trades)
    pd.testing.assert_frame_equal(base.market.bonds, other.market.bonds)


def test_hostile_rows_are_quarantined_with_reasons(tmp_path: Path, cfg: LanternConfig) -> None:
    res = load_market(write_dir(tmp_path, "csv"), cfg)
    q = res.quarantine
    reasons = dict(zip(q["key"] + "|" + q["table"], q["reason"], strict=True))
    assert "duplicate ISIN" in reasons["INE001A07AA1|bonds"]
    assert "not on the configured scale" in reasons["INE004D07EE7|bonds"]
    assert "maturity_date must be after issue_date" in reasons["INE005E07FF0|bonds"]
    trade_reasons = set(q.loc[q["table"] == "trades", "reason"])
    assert {"unknown ISIN", "non-positive price", "settlement outside the bond's life"} <= (
        trade_reasons
    )
    assert len(res.market.bonds) == 4
    assert res.market.bonds.loc["INE001A07AA1", "rating"] == "AAA"
    assert res.market.bonds.loc["INE002B08CC3", "coupon_type"] == "zero"


def test_derivations_and_inferences(tmp_path: Path, cfg: LanternConfig) -> None:
    res = load_market(write_dir(tmp_path, "csv"), cfg)
    t = res.market.trades.set_index(["isin", "day"])
    assert np.isfinite(res.market.trades[["price", "yld"]].to_numpy()).all()
    yield_only = res.market.trades[res.market.trades["isin"] == "INE002B08CC3"].iloc[0]
    assert yield_only["yld"] == pytest.approx(0.074, abs=1e-10)
    assert 60 < yield_only["price"] < 100
    conflicted = res.market.trades[
        (res.market.trades["isin"] == "INE001A07AB9") & (res.market.trades["price"] == 101.0)
    ].iloc[0]
    assert conflicted["yld"] < 0.10  # the 45% yield was inconsistent and replaced
    joined = " | ".join(res.inferences)
    for phrase in ("percent", "timezone-naive", "derived from yield", "inconsistent", "seniority"):
        assert phrase in joined
    assert len(t) == len(res.market.trades)
    assert res.market.ratings.iloc[0]["issuer_id"] == "I3"
    assert len(res.market.curve) == 5


def test_missing_required_table_or_column(tmp_path: Path, cfg: LanternConfig) -> None:
    d = write_dir(tmp_path, "csv")
    (d / "curve.csv").unlink()
    with pytest.raises(DataError, match="curve"):
        load_market(d, cfg)
    d2 = write_dir(tmp_path / "b", "csv", bonds=BONDS.drop(columns=["Maturity"]))
    with pytest.raises(DataError, match="maturity_date"):
        load_market(d2, cfg)


def test_row_order_does_not_matter(tmp_path: Path, cfg: LanternConfig) -> None:
    """INV-10: ingestion output is independent of input row order."""
    a = load_market(write_dir(tmp_path / "a", "csv"), cfg)
    shuffled = pd.read_csv(tmp_path / "a" / "trades.csv", dtype=str).sample(frac=1, random_state=3)
    b = load_market(write_dir(tmp_path / "b", "csv", trades=shuffled), cfg)
    pd.testing.assert_frame_equal(a.market.trades, b.market.trades)


def test_future_rows_do_not_change_snapshot(tmp_path: Path, cfg: LanternConfig) -> None:
    """INV-2 (data layer): appending later trades leaves every earlier snapshot unchanged."""
    base = load_market(write_dir(tmp_path / "a", "csv"), cfg)
    raw = pd.read_csv(tmp_path / "a" / "trades.csv", dtype=str)
    extra = pd.DataFrame(
        {
            "Security": ["INE001A07AA1"] * 2,
            "Trade Time": ["2026-06-10 10:00", "2026-07-01 10:00"],
            "Price": ["50", "150"],
            "YTM": ["", ""],
            "Value": ["1e7", "1e7"],
        }
    )
    more = load_market(write_dir(tmp_path / "b", "csv", trades=pd.concat([raw, extra])), cfg)
    cutoff = int(base.market.trades["day"].max())
    for frame in ("trades", "curve", "ratings"):
        pd.testing.assert_frame_equal(
            getattr(base.market.snapshot(cutoff), frame),
            getattr(more.market.snapshot(cutoff), frame),
        )


def test_bond_rating_seeded_before_first_action(tmp_path: Path, cfg: LanternConfig) -> None:
    """A master carrying the post-action rating is re-seeded to the action's old rating, so
    replaying the action does not double-count it or leak it into earlier dates."""
    current = BONDS.copy()
    current.loc[current["Issuer"] == "I3", "Credit Rating"] = "BBB+"
    res = load_market(write_dir(tmp_path, "csv", bonds=current), cfg)
    bonds = res.market.bonds
    assert bonds.loc["INE003C07DD5", "rating"] == "A"
    assert bonds.loc["INE003C07DD5", "rating_ordinal"] == cfg_ordinal(cfg, "A")
    assert bonds.loc["INE001A07AA1", "rating"] == "AAA"  # no actions: master kept
    assert any("re-seeded" in note for note in res.inferences)
    untouched = load_market(write_dir(tmp_path / "b", "csv"), cfg)
    assert not any("re-seeded" in note for note in untouched.inferences)


def cfg_ordinal(cfg: LanternConfig, rating: str) -> int:
    return RatingScale.from_config(cfg.ratings).ordinal(rating)


def test_mixed_timezone_stamps(tmp_path: Path, cfg: LanternConfig) -> None:
    """Naive stamps are local; offset-carrying stamps keep their offset; junk is quarantined."""
    base = pd.read_csv(write_dir(tmp_path / "a", "csv") / "trades.csv", dtype=str)
    mixed = base.copy()
    mixed.loc[0, "Trade Time"] = "2026-06-01 04:45+00:00"  # = 10:15 IST, same as row 0
    mixed.loc[5, "Trade Time"] = "not a date"
    res = load_market(write_dir(tmp_path / "b", "csv", trades=mixed), cfg)
    ref = load_market(tmp_path / "a", cfg)
    first = res.market.trades[res.market.trades["isin"] == "INE001A07AA1"]
    assert first["ts"].iloc[0] == ref.market.trades["ts"].iloc[0]
    assert "unparseable timestamp" in set(res.quarantine["reason"])
    assert any("mix timezones" in note for note in res.inferences)
