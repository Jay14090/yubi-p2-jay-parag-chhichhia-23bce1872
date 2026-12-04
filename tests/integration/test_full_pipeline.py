"""Whole-pipeline invariants: snapshot, fit, calibrate and value, end to end."""

from __future__ import annotations

import datetime as dt
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lantern.core.config import LanternConfig
from lantern.core.dates import to_days
from lantern.ingest.adapters import load_market
from lantern.valuation import value_as_of


def _as_of(data_dir: Path) -> int:
    days = pd.to_datetime(pd.read_csv(data_dir / "trades.csv")["ts"]).dt.date.unique()
    return to_days(sorted(days)[int(len(days) * 0.85)])


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _value(data_dir: Path, cfg: LanternConfig, as_of: int) -> pd.DataFrame:
    return value_as_of(load_market(data_dir, cfg), cfg, as_of)


@pytest.fixture(scope="module")
def baseline(small_market: Path, small_cfg: LanternConfig) -> tuple[int, pd.DataFrame]:
    as_of = _as_of(small_market / "data")
    return as_of, _value(small_market / "data", small_cfg, as_of)


def test_appending_future_records_changes_nothing(
    tmp_path: Path, small_market: Path, small_cfg: LanternConfig, baseline: tuple[int, pd.DataFrame]
) -> None:
    """INV-2 (full pipeline): valuations as of t are byte-identical after appending trades,
    curve quotes, rating actions and a newly issued bond, all dated after t."""
    as_of, before = baseline
    d = _copy(small_market / "data", tmp_path / "future")
    t_date = dt.date(1970, 1, 1) + dt.timedelta(days=as_of)
    later = [t_date + dt.timedelta(days=k) for k in range(1, 40)]
    rng = np.random.default_rng(0)

    trades = pd.read_csv(d / "trades.csv", dtype=str)
    extra = trades.sample(300, random_state=1).copy()
    extra["ts"] = [f"{later[int(k)]}T11:00:00+05:30" for k in rng.integers(0, 39, 300)]
    extra["price"] = (pd.to_numeric(extra["price"]) * 0.7).round(4).astype(str)
    extra["yield"] = ""
    extra["trade_id"] = [f"future{k}" for k in range(300)]
    pd.concat([trades, extra]).to_csv(d / "trades.csv", index=False)

    curve = pd.read_csv(d / "curve.csv")
    shifted = curve[curve["date"] == curve["date"].max()].copy()
    for k, day in enumerate(later[:10]):
        block = shifted.copy()
        block["date"] = str(day)
        block["yield"] = block["yield"] + 1.0 + 0.1 * k
        curve = pd.concat([curve, block])
    curve.to_csv(d / "curve.csv", index=False)

    ratings = pd.read_csv(d / "ratings.csv")
    bonds = pd.read_csv(d / "bonds.csv", dtype=str)
    issuer = bonds["issuer_id"].iloc[0]
    ratings = pd.concat(
        [
            ratings,
            pd.DataFrame(
                [
                    {
                        "date": str(later[2]),
                        "issuer_id": issuer,
                        "old_rating": bonds["rating"].iloc[0],
                        "new_rating": "BB",
                        "agency": "CRISIL",
                    }
                ]
            ),
        ]
    )
    ratings.to_csv(d / "ratings.csv", index=False)

    new_bond = bonds.iloc[[0]].copy()
    new_bond["isin"] = "INE99Z999999"
    new_bond["issuer_id"] = "ISSNEW"
    new_bond["sector"] = "Brand New Sector"
    new_bond["issue_date"] = str(later[5])
    pd.concat([bonds, new_bond]).to_csv(d / "bonds.csv", index=False)

    after = _value(d, small_cfg, as_of)
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_runs_are_byte_identical(
    small_market: Path, small_cfg: LanternConfig, baseline: tuple[int, pd.DataFrame]
) -> None:
    """INV-1: same data, config and seed give byte-identical valuations."""
    as_of, first = baseline
    second = _value(small_market / "data", small_cfg, as_of)
    digest = [hashlib.sha256(f.to_csv(index=False).encode()).hexdigest() for f in (first, second)]
    assert digest[0] == digest[1]


def test_row_order_and_isin_labels_do_not_matter(
    tmp_path: Path, small_market: Path, small_cfg: LanternConfig, baseline: tuple[int, pd.DataFrame]
) -> None:
    """INV-10 (full pipeline): shuffling every input file's rows and relabelling ISINs
    leaves every valuation number unchanged."""
    as_of, before = baseline
    d = _copy(small_market / "data", tmp_path / "shuffled")
    bonds = pd.read_csv(d / "bonds.csv", dtype=str)
    relabel = {isin: f"XS{k:010d}" for k, isin in enumerate(bonds["isin"])}
    for name in ("bonds", "trades", "curve", "ratings"):
        frame = pd.read_csv(d / f"{name}.csv", dtype=str)
        if "isin" in frame:
            frame["isin"] = frame["isin"].map(relabel)
        frame.sample(frac=1.0, random_state=7).to_csv(d / f"{name}.csv", index=False)
    after = _value(d, small_cfg, as_of)
    after["isin"] = after["isin"].map({v: k for k, v in relabel.items()})
    after = after.sort_values("isin").reset_index(drop=True)
    ref = before.sort_values("isin").reset_index(drop=True)
    numeric = ref.select_dtypes(include=[np.number]).columns
    pd.testing.assert_frame_equal(
        ref[numeric], after[numeric], check_exact=False, rtol=1e-9, atol=1e-9
    )
    assert (ref["confidence_grade"] == after["confidence_grade"]).all()


def test_face_value_scaling_leaves_prices_per_100_unchanged(
    tmp_path: Path, small_market: Path, small_cfg: LanternConfig, baseline: tuple[int, pd.DataFrame]
) -> None:
    """INV-10 (face value): quoting every bond on a face of 1,000 or 1,00,000 instead of 100
    changes no valuation, since prices, spreads and intervals are all per 100 face."""
    as_of, before = baseline
    for k, factor in enumerate((10.0, 1000.0)):
        d = _copy(small_market / "data", tmp_path / f"face{k}")
        bonds = pd.read_csv(d / "bonds.csv", dtype=str)
        bonds["face_value"] = (bonds["face_value"].astype(float) * factor).map(repr)
        bonds.to_csv(d / "bonds.csv", index=False)
        after = _value(d, small_cfg, as_of)
        numeric = before.select_dtypes(include=[np.number]).columns
        pd.testing.assert_frame_equal(before[numeric], after[numeric], check_exact=True)


def test_live_valuation_uses_every_trade_including_cold_start_issuers(
    small_market: Path, baseline: tuple[int, pd.DataFrame]
) -> None:
    """The evaluation withholds cold-start issuers' early trades; live valuation must not.
    Every bond that traded on or before the as-of date reports its own staleness."""
    as_of, frame = baseline
    trades = pd.read_csv(small_market / "data" / "trades.csv")
    days = pd.to_datetime(trades["ts"]).dt.date.map(to_days)
    traded = set(trades.loc[days <= as_of, "isin"])
    seen = frame[frame["isin"].isin(traded)]
    assert len(seen) > 0
    assert (seen["staleness_days"] >= 0).all()
    assert not seen["method_flags"].str.contains("rating_matrix_fallback").any()


def test_live_valuation_survives_aci_levels_at_the_cap(
    small_market: Path, small_cfg: LanternConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INV-14: when ACI pushes the levels to their cap, small Mondrian groups have no finite
    conformal quantile; valuation uses the same finite rule as the backtest instead of
    failing the whole universe, and every interval stays finite and nested."""
    from lantern.model.pipeline import fit_model  # noqa: PLC0415
    from lantern.valuation import LiveCalibration, live_calibration, value_universe  # noqa: PLC0415

    ingest = load_market(small_market / "data", small_cfg)
    fit = fit_model(ingest, small_cfg, hold_out_cold_start=False)
    live = live_calibration(fit)
    cap = small_cfg.calibration.aci.max_level
    monkeypatch.setattr(LiveCalibration, "levels", lambda self: (cap, cap, cap))
    frame = value_universe(fit, live)
    lo = frame[[f"spread_lo_{k}" for k in (80, 90, 95)]].to_numpy()
    hi = frame[[f"spread_hi_{k}" for k in (80, 90, 95)]].to_numpy()
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert (np.diff(hi, axis=1) >= -1e-9).all()
