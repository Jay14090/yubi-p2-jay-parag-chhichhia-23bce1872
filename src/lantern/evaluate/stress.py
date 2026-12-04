"""Stress scenarios: transform the observed market from a start day, refit, re-evaluate.

Scenarios act on the data the system sees, never on the model:

* ``rate_shock``: +100 bps parallel on every government quote and every trade yield;
* ``rate_twist``: government quotes and trade yields move by ``100 * (T - 5) / 10`` bps
  (clipped to +/-100), steepening the curve around 5 years;
* ``credit_event``: the most traded issuer is downgraded three notches on the start day and
  its trades reprice 300 bps wider from then on;
* ``sector_stress``: the most traded sector's trades widen by up to 150 bps, ramped in over
  ten trading days;
* ``liquidity_drought``: no trades at all for 30 calendar days from the start day.

The start day is ten trading days into the test block, so calibration never sees the shock
and static conformal is caught out; ACI is expected to adapt. Hyperparameters are reused
from the base fit (the scenario starts after the training block, so they would not change).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lantern.core.config import LanternConfig
from lantern.core.dates import from_days
from lantern.core.snapshot import MarketData
from lantern.evaluate import metrics
from lantern.evaluate.backtest import Backtest, run_backtest
from lantern.ingest.adapters import IngestResult
from lantern.model.pipeline import ModelFit, fit_model
from lantern.pricing import engine
from lantern.valuation import live_calibration, snapshot_ingest, value_universe

SCENARIOS = ("rate_shock", "rate_twist", "credit_event", "sector_stress", "liquidity_drought")
DROUGHT_DAYS = 30


@dataclass(frozen=True)
class Scenario:
    name: str
    start_day: int
    detail: dict[str, Any]
    ingest: IngestResult


def _reprice(
    trades: pd.DataFrame, mask: np.ndarray, shift: np.ndarray, ingest: IngestResult
) -> pd.DataFrame:
    out = trades.copy()
    if not mask.any():
        return out
    sel = out.loc[mask]
    batch = engine.prepare(
        ingest.universe.table,
        sel["bond"].to_numpy(dtype=np.int64),
        sel["settle"].to_numpy(dtype=np.int64),
    )
    y_new = sel["yld"].to_numpy(dtype=np.float64) + shift[mask]
    out.loc[mask, "yld"] = y_new
    out.loc[mask, "price"] = engine.clean_from_yield(batch, y_new)
    return out


def build_scenario(ingest: IngestResult, base: ModelFit, name: str) -> Scenario:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {SCENARIOS}")
    m = ingest.market
    test_days = np.unique(base.trades.loc[base.trades["split"] == "test", "day"])
    start = int(test_days[min(10, len(test_days) - 1)])
    trades, curve, ratings = m.trades, m.curve, m.ratings
    after = trades["day"].to_numpy() >= start
    detail: dict[str, Any] = {"start": str(from_days(start))}
    tenor = (
        ingest.universe.table.maturity()[trades["bond"].to_numpy()] - trades["day"].to_numpy()
    ) / 365.25

    if name in ("rate_shock", "rate_twist"):

        def move(t: np.ndarray) -> np.ndarray:
            if name == "rate_shock":
                return np.full(len(t), 0.01)
            return np.clip(0.01 * (t - 5.0) / 10.0, -0.01, 0.01)

        trades = _reprice(trades, after, move(tenor), ingest)
        curve = curve.copy()
        c_after = curve["day"].to_numpy() >= start
        curve.loc[c_after, "yld"] = curve.loc[c_after, "yld"] + move(
            curve.loc[c_after, "tenor_years"].to_numpy()
        )
    elif name == "credit_event":
        issuer_of = m.bonds["issuer_id"].to_numpy()[trades["bond"].to_numpy()]
        busiest = pd.Series(issuer_of[after]).value_counts().index[0]
        hit = after & (issuer_of == busiest)
        trades = _reprice(trades, hit, np.full(len(trades), 0.03), ingest)
        scale = base.data.scale
        bt = base.trades
        in_force = bt.loc[
            (bt["day"] >= start) & (bt["isin"].map(m.bonds["issuer_id"]) == busiest), "rating_pred"
        ]
        current = int(in_force.iloc[0])
        old, new = scale.scale[current], scale.scale[min(current + 3, len(scale.scale) - 2)]
        ratings = pd.concat(
            [
                ratings,
                pd.DataFrame(
                    [
                        {
                            "day": start,
                            "issuer_id": busiest,
                            "old_rating": old,
                            "new_rating": new,
                            "agency": "SCENARIO",
                        }
                    ]
                ),
            ]
        )
        ratings = ratings.sort_values(["day", "issuer_id"], kind="stable").reset_index(drop=True)
        detail.update({"issuer": busiest, "old_rating": old, "new_rating": new})
    elif name == "sector_stress":
        sector_of = m.bonds["sector"].to_numpy()[trades["bond"].to_numpy()]
        busiest = pd.Series(sector_of[after]).value_counts().index[0]
        days = np.unique(trades["day"].to_numpy())
        rank = np.searchsorted(days, trades["day"].to_numpy()) - np.searchsorted(days, start)
        ramp = np.clip((rank + 1) / 10.0, 0.0, 1.0)
        hit = after & (sector_of == busiest)
        trades = _reprice(trades, hit, 0.015 * ramp, ingest)
        detail["sector"] = busiest
    else:
        end = start + DROUGHT_DAYS
        trades = trades[~((trades["day"] >= start) & (trades["day"] < end))].reset_index(drop=True)
        detail["end"] = str(from_days(end))
    market = MarketData(bonds=m.bonds, trades=trades, curve=curve, ratings=ratings)
    stressed = IngestResult(
        market,
        ingest.universe,
        ingest.quarantine,
        ingest.inferences,
        ingest.calendar,
        ingest.sources,
    )
    return Scenario(name, start, detail, stressed)


def run_scenario(
    ingest: IngestResult,
    cfg: LanternConfig,
    base: ModelFit,
    name: str,
    base_bt: Backtest | None = None,
) -> dict[str, Any]:
    """Refit on the stressed market and compare static and adaptive coverage after the start.

    Weekly coverage of the unstressed static intervals over the same weeks (``base_static``)
    separates the scenario's effect from drift already present in the test block."""
    sc = build_scenario(ingest, base, name)
    if base_bt is None:
        base_bt = run_backtest(base)
    history = base.history if name not in ("rate_shock", "rate_twist") else None
    fit = fit_model(sc.ingest, cfg, history=history, hyper=base.estimate.hyper)
    bt = run_backtest(fit)
    test = bt.test
    j = bt.headline_index()
    y = test["z_bps"].to_numpy(dtype=np.float64)
    post = test["day"].to_numpy() >= sc.start_day
    out: dict[str, Any] = {"scenario": name, **sc.detail}
    weekly = []
    week = (test["day"].to_numpy() - sc.start_day) // 7
    for method in ("lantern_mondrian", "lantern_aci"):
        mth = bt.methods[method]
        inside = (y >= mth.lo[:, j]) & (y <= mth.hi[:, j])
        out[method] = {
            "post_coverage_90": metrics.wilson(int(inside[post].sum()), int(post.sum())).as_dict(),
            "post_mean_width_90": float(np.mean(mth.hi[post, j] - mth.lo[post, j])),
            "pre_mean_width_90": float(np.mean(mth.hi[~post, j] - mth.lo[~post, j]))
            if (~post).any()
            else float("nan"),
            "post_mae": metrics.point_errors(y[post], mth.pred[post])["mae"],
        }
        weekly.append(
            {int(w): float(inside[post & (week == w)].mean()) for w in np.unique(week[post])}
        )
    bt0 = base_bt.test
    y0 = bt0["z_bps"].to_numpy(dtype=np.float64)
    m0 = base_bt.methods["lantern_mondrian"]
    in0 = (y0 >= m0.lo[:, j]) & (y0 <= m0.hi[:, j])
    week0 = (bt0["day"].to_numpy() - sc.start_day) // 7
    out["weekly_coverage_90"] = [
        {
            "week": w,
            "static": weekly[0][w],
            "adaptive": weekly[1][w],
            "base_static": float(in0[week0 == w].mean()) if (week0 == w).any() else None,
            "n": int((post & (week == w)).sum()),
        }
        for w in sorted(weekly[0])
    ]
    if name == "credit_event":
        issuer = sc.detail["issuer"]
        hit = test["isin"].map(fit.bonds["issuer_id"]).to_numpy() == issuer
        width = bt.methods["lantern_aci"].hi[:, j] - bt.methods["lantern_aci"].lo[:, j]
        out["issuer_effect"] = {
            "pre_pred_bps": float(np.mean(test.loc[hit & ~post, "pred_bps"]))
            if (hit & ~post).any()
            else float("nan"),
            "post_pred_bps": float(np.mean(test.loc[hit & post, "pred_bps"])),
            "pre_width_90": float(np.mean(width[hit & ~post]))
            if (hit & ~post).any()
            else float("nan"),
            "post_width_90": float(np.mean(width[hit & post])),
        }
    if name == "liquidity_drought":
        out["drought"] = _drought_valuations(sc, cfg, base)
    return out


def _drought_valuations(sc: Scenario, cfg: LanternConfig, base: ModelFit) -> dict[str, Any]:
    """Universe valuations at the start and end of the drought (snapshot fits)."""
    end = sc.start_day + DROUGHT_DAYS - 1
    rows = {}
    for label, day in (("start", sc.start_day - 1), ("end", end)):
        snap = snapshot_ingest(sc.ingest, day, cfg)
        fit = fit_model(snap, cfg, history=base.history, hyper=base.estimate.hyper)
        v = value_universe(fit, live_calibration(fit), day, comparables=False)
        width = v["spread_hi_90"] - v["spread_lo_90"]
        rows[label] = {
            "as_of": str(from_days(day)),
            "mean_width_90": float(width.mean()),
            "median_staleness": float(v["staleness_days"].replace(-1, np.nan).median()),
            "grades": {
                g: int(n) for g, n in v["confidence_grade"].value_counts().sort_index().items()
            },
        }
    return rows
