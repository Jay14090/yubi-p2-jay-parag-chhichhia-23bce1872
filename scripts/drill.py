"""Live-change drills on the sample market: each changes only config or data, refits and
prints before/after values. Usage: python scripts/drill.py {1,2,5,6}"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import lantern  # noqa: F401  (caps BLAS threads before numpy loads)
from lantern.app import run_pipeline
from lantern.core.config import load_config
from lantern.core.dates import from_days, to_days
from lantern.ingest.adapters import load_market
from lantern.valuation import value_as_of

ROOT = Path(__file__).resolve().parents[1]
DATA, TRUTH = ROOT / "data/sample", ROOT / "data/truth/sample"
CFG = load_config(ROOT / "config/default.yaml")


def _copy() -> Path:
    d = Path(tempfile.mkdtemp(prefix="lantern-drill-")) / "data"
    shutil.copytree(DATA, d)
    return d


def _as_of(data: Path) -> int:
    return to_days(pd.to_datetime(pd.read_csv(data / "trades.csv")["ts"]).dt.date.max())


def _value(data: Path, as_of: int, cfg=CFG) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    return value_as_of(load_market(data, cfg), cfg, as_of).set_index("isin")


def drill_1() -> None:
    """Target coverage 90% -> 95%: width and empirical coverage on the test block."""
    res = run_pipeline(CFG, DATA, TRUTH, ablations=False, stress=False)
    m = res.results["backtest"]["methods"]["lantern_aci"]
    for lv in ("0.90", "0.95"):
        print(
            f"target {lv}: mean width {m['mean_width_bps'][lv]:.1f} bps, "
            f"empirical coverage {m['coverage'][lv]['coverage']:.3f}"
        )
    cal = CFG.calibration.model_copy(update={"headline_level": 0.95})
    print(
        "headline_level 0.90 -> 0.95 validates:",
        CFG.model_copy(update={"calibration": cal}).calibration.headline_level,
    )


def drill_2() -> None:
    """Two-notch downgrade of the most active issuer, dated the day before the as-of date."""
    d = _copy()
    as_of = _as_of(d)
    bonds = pd.read_csv(d / "bonds.csv")
    trades = pd.read_csv(d / "trades.csv")
    issuer = trades["isin"].map(bonds.set_index("isin")["issuer_id"]).value_counts().index[0]
    before = _value(d, as_of)
    scale = list(CFG.ratings.scale)
    old = before.loc[before["issuer_id"] == issuer, "rating"].iloc[0]
    new = scale[min(scale.index(old) + 2, len(scale) - 2)]
    ratings = pd.read_csv(d / "ratings.csv")
    row = {
        "date": str(from_days(as_of - 1)),
        "issuer_id": issuer,
        "old_rating": old,
        "new_rating": new,
        "agency": "DRILL",
    }
    pd.concat([ratings, pd.DataFrame([row])]).to_csv(d / "ratings.csv", index=False)
    after = _value(d, as_of)
    sector = before.loc[before["issuer_id"] == issuer, "sector"].iloc[0]
    for label, sel in (
        ("downgraded issuer", before["issuer_id"] == issuer),
        (
            f"same sector ({sector}), other issuers",
            (before["sector"] == sector) & (before["issuer_id"] != issuer),
        ),
    ):
        idx = before.index[sel]
        w0 = (before.loc[idx, "spread_hi_90"] - before.loc[idx, "spread_lo_90"]).mean()
        w1 = (after.loc[idx, "spread_hi_90"] - after.loc[idx, "spread_lo_90"]).mean()
        print(
            f"{label}: {len(idx)} bonds, spread {before.loc[idx, 'z_spread_bps'].mean():.1f}"
            f" -> {after.loc[idx, 'z_spread_bps'].mean():.1f} bps, 90% width {w0:.1f} -> "
            f"{w1:.1f} bps"
        )
    print(
        f"issuer {issuer}: {old} -> {new}; flags after:",
        after.loc[before["issuer_id"] == issuer, "method_flags"].iloc[0],
    )


def drill_5() -> None:
    """One bond from semi-annual ACT/ACT-ICMA to annual 30/360, checked against QuantLib."""
    d = _copy()
    bonds = pd.read_csv(d / "bonds.csv")
    trades = pd.read_csv(d / "trades.csv")
    as_of = _as_of(d)
    alive = pd.to_datetime(bonds["maturity_date"]).dt.date > from_days(as_of + 30)
    pick = bonds[
        (bonds["frequency"] == 2)
        & (bonds["day_count"] == "ACT/ACT-ICMA")
        & alive
        & bonds["isin"].isin(trades["isin"])
    ].iloc[0]
    before = _value(d, as_of).loc[pick["isin"]]
    bonds.loc[bonds["isin"] == pick["isin"], ["frequency", "day_count"]] = [1, "30/360"]
    bonds.to_csv(d / "bonds.csv", index=False)
    after = _value(d, as_of).loc[pick["isin"]]
    for k in ("accrued", "clean_price", "ytm", "z_spread_bps"):
        print(f"{pick['isin']} {k}: {before[k]:.6f} -> {after[k]:.6f}")
    try:
        from lantern.bench import oracle  # noqa: PLC0415 (QuantLib is optional)
        from lantern.calendar.business import load_calendar  # noqa: PLC0415
        from lantern.pricing.universe import terms_from_row  # noqa: PLC0415

        ing = load_market(d, CFG)
        row = ing.universe.bonds.loc[pick["isin"]]
        terms = terms_from_row(row.to_dict(), CFG, pick["isin"])
        cal = load_calendar(CFG.conventions.calendar_file, CFG.conventions.weekend_days)
        qb = oracle.ql_bond(terms, oracle.ql_calendar(cal), CFG.conventions.maturity_bdc, False)
        settle = from_days(int(ing.universe.settlement(np.array([as_of]))[0]))
        qc, qa = oracle.ql_prices(qb, terms, settle, float(after["ytm"]))
        print(
            f"QuantLib at the same yield: clean {qc:.6f} (diff {qc - after['clean_price']:.1e}),"
            f" accrued {qa:.6f} (diff {qa - after['accrued']:.1e})"
        )
    except ImportError:
        print("QuantLib not installed: oracle check skipped")


def drill_6() -> None:
    """A new issuer in a new sector with no trading history."""
    d = _copy()
    bonds = pd.read_csv(d / "bonds.csv")
    trades = pd.read_csv(d / "trades.csv")
    as_of = _as_of(d)
    alive = pd.to_datetime(bonds["maturity_date"]).dt.date > from_days(as_of + 30)
    template = bonds[alive & bonds["isin"].isin(trades["isin"])].iloc[0].copy()
    twin_isin = template["isin"]
    template["isin"], template["issuer_id"] = "INE999Z01001", "ISSNEW"
    template["issuer_name"], template["sector"] = "New Issuer", "Space"
    pd.concat([bonds, template.to_frame().T]).to_csv(d / "bonds.csv", index=False)
    v = _value(d, as_of)
    for name, r in (
        ("same terms, traded issuer", v.loc[twin_isin]),
        ("new issuer, new sector", v.loc["INE999Z01001"]),
    ):
        print(
            f"{name}: spread {r['z_spread_bps']:.1f} bps, 90% width "
            f"{r['spread_hi_90'] - r['spread_lo_90']:.1f} bps, grade {r['confidence_grade']}, "
            f"flags {r['method_flags']}"
        )


if __name__ == "__main__":
    {"1": drill_1, "2": drill_2, "5": drill_5, "6": drill_6}[sys.argv[1]]()
