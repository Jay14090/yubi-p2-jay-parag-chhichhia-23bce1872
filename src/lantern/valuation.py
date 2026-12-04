"""Valuations: a fair value with calibrated intervals for every bond as of a date.

``value_as_of`` is the whole inference path for one as-of date: the market is cut to what
was known at that close (``MarketData.snapshot``), the model is fitted on that snapshot
alone, conformal calibration is fitted on the snapshot's calibration block and the ACI
levels are streamed through its test block, and every live bond is valued. Nothing after
the as-of date can reach any step (INV-2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.calibration.conformal import ACIState, Calibrator, staleness_band
from lantern.calibration.intervals import (
    clean_from_spread,
    confidence_grade,
    effective_observations,
    map_intervals,
    spread_bounds,
    yield_from_clean,
)
from lantern.core.config import LanternConfig
from lantern.core.dates import from_days
from lantern.core.errors import DataError, OutputError
from lantern.core.snapshot import MarketData
from lantern.curve.multi import params_asof, zero_rates_multi
from lantern.ingest.adapters import IngestResult
from lantern.model.estimates import SpreadEstimates, spread_estimates
from lantern.model.pipeline import ModelFit, fit_model
from lantern.model.runner import NEVER
from lantern.pricing import engine
from lantern.pricing.universe import Universe

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BPS = 1e4


def snapshot_ingest(ingest: IngestResult, as_of: int, cfg: LanternConfig) -> IngestResult:
    """The ingest result restricted to records known at the close of ``as_of``.

    Bonds issued later are dropped and the universe is rebuilt, so bond indices, issuer and
    sector lists (and anything derived from them) cannot depend on later records."""
    snap = ingest.market.snapshot(as_of)
    bonds = snap.bonds
    if len(bonds) == len(ingest.market.bonds):
        universe = ingest.universe
    else:
        universe = Universe.build(bonds, cfg, ingest.calendar)
    trades = snap.trades.copy()
    trades["bond"] = universe.index_of(trades["isin"])
    trades = trades[trades["bond"] >= 0].reset_index(drop=True)
    market = MarketData(bonds=bonds, trades=trades, curve=snap.curve, ratings=snap.ratings)
    return IngestResult(
        market, universe, ingest.quarantine, ingest.inferences, ingest.calendar, ingest.sources
    )


def groups(fit: ModelFit, staleness: FloatArray, rating: IntArray) -> tuple[IntArray, IntArray]:
    band = staleness_band(staleness, fit.cfg.calibration.staleness_edges_days)
    return band, fit.structure.bucket_of_rating[np.asarray(rating, dtype=np.int64)]


def fit_calibrator(fit: ModelFit, frame: pd.DataFrame) -> Calibrator:
    """Mondrian calibrator from a block of causal trade predictions."""
    y = frame["z_bps"].to_numpy(dtype=np.float64)
    score = np.abs(y - frame["pred_bps"].to_numpy()) / frame["sigma"].to_numpy()
    band, bucket = groups(
        fit,
        frame["staleness"].to_numpy(dtype=np.float64),
        frame["rating_pred"].to_numpy(dtype=np.int64),
    )
    return Calibrator.fit(
        score,
        band,
        bucket,
        len(fit.cfg.calibration.staleness_edges_days) + 1,
        fit.structure.n_buckets,
        fit.cfg.calibration,
    )


def stream_aci(fit: ModelFit, cal: Calibrator, frame: pd.DataFrame) -> ACIState:
    """ACI levels after streaming a block of trades day by day."""
    aci = ACIState.start(fit.cfg.calibration)
    y = frame["z_bps"].to_numpy(dtype=np.float64)
    mean = frame["pred_bps"].to_numpy(dtype=np.float64)
    sigma = frame["sigma"].to_numpy(dtype=np.float64)
    band, bucket = groups(
        fit,
        frame["staleness"].to_numpy(dtype=np.float64),
        frame["rating_pred"].to_numpy(dtype=np.int64),
    )
    days = frame["day"].to_numpy()
    _, starts = np.unique(days, return_index=True)
    bounds = [*starts.tolist(), len(days)]
    for k in range(len(starts)):
        sl = slice(bounds[k], bounds[k + 1])
        m = cal.multipliers(band[sl], bucket[sl], levels=aci.current(), mondrian=True)
        m = np.where(np.isfinite(m), m, float(np.max(cal.scores)))
        miss = np.abs(y[sl] - mean[sl])[:, None] > m * sigma[sl, None]
        aci.update(miss)
    return aci


@dataclass(frozen=True)
class LiveCalibration:
    calibrator: Calibrator
    aci: ACIState
    adaptive: bool

    def levels(self) -> tuple[float, ...]:
        return self.aci.current() if self.adaptive else self.aci.target


def live_calibration(fit: ModelFit, adaptive: bool = True) -> LiveCalibration:
    t = fit.trades
    cal = fit_calibrator(fit, t[t["split"] == "calib"])
    aci = stream_aci(fit, cal, t[t["split"] == "test"])
    return LiveCalibration(cal, aci, adaptive)


def _flags(fit: ModelFit, est: SpreadEstimates, issuer_ids: list[str]) -> list[str]:
    fc = fit.cfg.calibration.flags
    ratings = fit.data.ratings
    recent = ratings[ratings["day"] > est.as_of - fc.rating_action_days]
    acted = set(recent["issuer_id"].astype(str))
    out = []
    for k in range(len(est.bond)):
        flags = []
        if est.staleness[k] <= fc.own_recent_days:
            flags.append("own_recent_trade")
        elif est.issuer_staleness[k] <= fc.issuer_recent_days:
            flags.append("issuer_curve")
        elif est.issuer_staleness[k] < NEVER:
            flags.append("sector_proxy")
        else:
            flags.append("rating_matrix_fallback")
        if issuer_ids[k] in acted:
            flags.append("post_rating_action")
        out.append(";".join(flags))
    return out


def _comparables(fit: ModelFit, est: SpreadEstimates) -> list[str]:
    """Top recent trades by approximate information weight ``Cov(s_i, y_j) / Var(y_j)``.

    Uses the as-of state covariance for every trade rather than the covariance when each
    trade arrived, so the weights are indicative, not an exact decomposition."""
    cc = fit.cfg.calibration.comparables
    t = fit.trades
    recent = t[(t["day"] > est.as_of - cc.window_days) & (t["day"] <= est.as_of) & ~t["gated"]]
    if cc.max_count == 0 or recent.empty:
        return ["[]"] * len(est.bond)
    st = fit.structure
    rb = recent["bond"].to_numpy(dtype=np.int64)
    ridx, rw = st.loadings(rb, est.as_of, recent["rating_pred"].to_numpy(dtype=np.int64))
    P = est.covariance
    r_var = fit.noise.variance(recent["size_cr"].to_numpy(dtype=np.float64))
    sub = P.entries(ridx[:, :, None], ridx[:, None, :])
    y_var = np.einsum("nc,ncd,nd->n", rw, sub, rw) + fit.run.final.v[rb] + r_var  # type: ignore[union-attr]
    issuer_of_trade = st.bond_issuer[rb]
    sector_of_trade = st.bond_sector[rb]
    out = []
    for k, bond in enumerate(est.bond.tolist()):
        cand = np.flatnonzero(
            (issuer_of_trade == st.bond_issuer[bond]) | (sector_of_trade == st.bond_sector[bond])
        )
        if len(cand) == 0:
            out.append("[]")
            continue
        hi_idx, hi_w = est.loadings_idx[k], est.loadings_w[k]
        cross = P.entries(hi_idx[None, :, None], ridx[cand][:, None, :])
        cov = np.einsum("c,ncd,nd->n", hi_w, cross, rw[cand])
        cov = cov + np.where(rb[cand] == bond, fit.run.final.v[bond], 0.0)  # type: ignore[union-attr]
        weight = cov / y_var[cand]
        top = cand[np.argsort(-weight)[: cc.max_count]]
        wt = weight[np.argsort(-weight)[: cc.max_count]]
        rows = [
            {
                "isin": str(recent["isin"].iloc[j]),
                "date": str(from_days(int(recent["day"].iloc[j]))),
                "spread_bps": round(float(recent["z_bps"].iloc[j]), 2),
                "notional_cr": round(float(recent["size_cr"].iloc[j]), 2),
                "weight": round(float(w_), 4),
            }
            for j, w_ in zip(top, wt, strict=True)
            if w_ > 0
        ]
        out.append(json.dumps(rows))
    return out


def value_universe(
    fit: ModelFit,
    live: LiveCalibration,
    as_of: int | None = None,
    isins: list[str] | None = None,
    comparables: bool = True,
) -> pd.DataFrame:
    """Valuation rows for every live bond (or the given ISINs) as of ``as_of``."""
    cfg = fit.cfg
    day = int(fit.run.last_day) if as_of is None else as_of  # type: ignore[arg-type]
    uni = fit.universe
    alive = uni.alive(day)
    if isins is not None:
        idx = uni.index_of(isins)
        if (idx < 0).any():
            missing = [i for i, k in zip(isins, idx, strict=True) if k < 0]
            raise DataError(f"unknown ISIN(s): {missing}")
        if not alive[idx].all():
            dead = [i for i, k in zip(isins, idx, strict=True) if not alive[k]]
            raise DataError(f"ISIN(s) not outstanding on the as-of date: {dead}")
        bonds = idx
    else:
        bonds = np.flatnonzero(alive).astype(np.int64)
    est = spread_estimates(fit, day, bonds)
    settle = uni.settlement(np.full(len(bonds), day, dtype=np.int64))
    batch = engine.prepare(uni.table, bonds, settle)
    curve = fit.history.asof(day)
    params = params_asof(fit.history, np.full(len(bonds), day, dtype=np.int64))
    zr = zero_rates_multi(params[batch.flow_req], np.maximum(batch.curve_times, 1e-6))

    dur = engine.spread_duration(batch, zr, est.mean / BPS)
    curve_var = curve.zero_variance(np.maximum(dur, 1e-3), cfg.curve.gradient_step) * BPS**2
    sigma = np.sqrt(est.sigma**2 + curve_var)
    std = np.sqrt(est.var + curve_var)
    band, bucket = groups(fit, est.staleness, est.rating)
    levels = live.levels()
    mult = live.calibrator.multipliers(band, bucket, levels=levels, mondrian=True)
    lo, hi = spread_bounds(est.mean, sigma, mult)
    iv = map_intervals(batch, zr, tuple(cfg.calibration.levels), lo, hi, cfg.solver)
    clean = clean_from_spread(batch, zr, est.mean)
    ytm = yield_from_clean(batch, clean, cfg.solver)
    rf_clean = clean_from_spread(batch, zr, np.zeros(len(bonds)))
    rf_ytm = yield_from_clean(batch, rf_clean, cfg.solver)
    n_eff = effective_observations(
        fit.noise.variance(np.full(len(bonds), cfg.run.reference_notional_cr)), est.latent_var
    )
    j = cfg.calibration.levels.index(cfg.calibration.headline_level)
    grade = confidence_grade(hi[:, j] - lo[:, j], n_eff, cfg.calibration.grades)
    bf = fit.bonds.iloc[bonds]
    frame = pd.DataFrame(
        {
            "isin": bf.index.to_numpy(),
            "issuer_id": bf["issuer_id"].to_numpy(),
            "sector": bf["sector"].to_numpy(),
            "rating": [cfg.ratings.scale[r] for r in est.rating],
            "as_of": str(from_days(day)),
            "clean_price": clean,
            "dirty_price": clean + batch.accrued,
            "accrued": batch.accrued,
            "ytm": ytm,
            "spread_bps": (ytm - rf_ytm) * BPS,
            "z_spread_bps": est.mean,
            "std_bps": std,
            "confidence_grade": grade,
            "staleness_days": est.staleness,
            "effective_observations": n_eff,
            "driver_market_bps": est.market,
            "driver_sector_bps": est.sector,
            "driver_issuer_bps": est.issuer,
            "driver_bond_bps": est.bond_effect,
            "driver_ml_bps": est.offset,
        }
    )
    for i, lv in enumerate(cfg.calibration.levels):
        tag = f"{round(lv * 100):d}"
        frame[f"spread_lo_{tag}"], frame[f"spread_hi_{tag}"] = (
            iv.spread_lo[:, i],
            iv.spread_hi[:, i],
        )
        frame[f"price_lo_{tag}"], frame[f"price_hi_{tag}"] = iv.price_lo[:, i], iv.price_hi[:, i]
        frame[f"yield_lo_{tag}"], frame[f"yield_hi_{tag}"] = iv.yield_lo[:, i], iv.yield_hi[:, i]
    frame["calibration_levels"] = json.dumps([round(x, 6) for x in levels])
    frame["method_flags"] = _flags(fit, est, bf["issuer_id"].astype(str).tolist())
    frame["comparables"] = _comparables(fit, est) if comparables else "[]"
    frame["model_version"] = cfg.run.model_version
    frame["config_hash"] = cfg.hash()
    numeric = frame.select_dtypes(include=[np.number])
    if not np.all(np.isfinite(numeric.to_numpy(dtype=np.float64))):
        bad = numeric.columns[~np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=0)]
        raise OutputError(f"non-finite values in valuation columns {list(bad)} (INV-14)")
    staleness = frame["staleness_days"].to_numpy()
    frame["staleness_days"] = np.where(staleness >= NEVER, -1, staleness).astype(np.int64)
    return frame


def value_as_of(
    ingest: IngestResult, cfg: LanternConfig, as_of: int, isins: list[str] | None = None
) -> pd.DataFrame:
    """Snapshot, fit, calibrate and value: the complete as-of inference path."""
    snap = snapshot_ingest(ingest, as_of, cfg)
    if snap.market.trades.empty:
        raise DataError(f"no trades on or before the as-of date {from_days(as_of)}")
    fit = fit_model(snap, cfg, hold_out_cold_start=False)
    return value_universe(fit, live_calibration(fit), as_of, isins)
