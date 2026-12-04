"""Walk-forward price-to-next-trade evaluation on the test block.

Every test trade is predicted from information before its day (the model's causal pass).
Conformal scores come from the calibration block only; the test block is touched once.
Lantern is reported with static (marginal), Mondrian and ACI calibration, next to the
baselines and the model ablations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern import valuation
from lantern.calibration.conformal import ACIState, Calibrator
from lantern.calibration.intervals import clean_from_spread
from lantern.curve.multi import params_asof, zero_rates_multi
from lantern.evaluate import metrics
from lantern.evaluate.baselines import baseline_predictions, fixed_band, gbm_baseline
from lantern.model.pipeline import ModelFit
from lantern.pricing import engine

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BAND_NAMES = ("<3d", "3-10d", "10-30d", "30-90d", "90d+")


@dataclass
class MethodEval:
    """A method's test-block predictions and intervals (spread bps)."""

    name: str
    pred: FloatArray
    lo: FloatArray
    hi: FloatArray
    crps: FloatArray | None = None
    pit: FloatArray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Backtest:
    fit: ModelFit
    test: pd.DataFrame
    levels: tuple[float, ...]
    calibrator: Calibrator
    methods: dict[str, MethodEval]
    aci: ACIState
    calib_n: int

    def headline_index(self) -> int:
        return self.levels.index(self.fit.cfg.calibration.headline_level)


def groups(fit: ModelFit, frame: pd.DataFrame) -> tuple[IntArray, IntArray]:
    return valuation.groups(
        fit,
        frame["staleness"].to_numpy(dtype=np.float64),
        frame["rating_pred"].to_numpy(dtype=np.int64),
    )


def _conformal_quantile_fn(
    cal: Calibrator,
    mean: FloatArray,
    sigma: FloatArray,
    band: IntArray,
    bucket: IntArray,
    mondrian: bool,
    n_grid: int,
) -> Callable[[float], FloatArray]:
    taus = [(k + 0.5) / n_grid for k in range(n_grid)]
    upper = sorted({round(abs(2 * t - 1), 12) for t in taus if t > 0.5})
    table = cal.tables(tuple(upper), mondrian=mondrian)
    pos = {lv: i for i, lv in enumerate(upper)}

    def q(tau: float) -> FloatArray:
        lv = round(abs(2 * tau - 1), 12)
        if lv == 0:
            return mean
        m = table[pos[lv]][band, bucket]
        m = np.where(np.isfinite(m), m, np.nanmax(np.where(np.isfinite(table), table, np.nan)))
        return np.asarray(mean + np.sign(tau - 0.5) * m * sigma)

    return q


def run_backtest(fit: ModelFit, ablations: dict[str, ModelFit] | None = None) -> Backtest:
    cfg = fit.cfg
    levels = tuple(cfg.calibration.levels)
    t = fit.trades
    calib = t[t["split"] == "calib"]
    cal = valuation.fit_calibrator(fit, calib)
    test_mask = (t["split"] == "test").to_numpy()
    test = t[test_mask].reset_index(drop=True)
    y = test["z_bps"].to_numpy(dtype=np.float64)
    mean = test["pred_bps"].to_numpy(dtype=np.float64)
    sigma = test["sigma"].to_numpy(dtype=np.float64)
    band, bucket = groups(fit, test)
    methods: dict[str, MethodEval] = {}
    n_grid = 99

    for name, mondrian in (("lantern_static", False), ("lantern_mondrian", True)):
        m = cal.multipliers(band, bucket, mondrian=mondrian)
        qf = _conformal_quantile_fn(cal, mean, sigma, band, bucket, mondrian, n_grid)
        s = np.abs(y - mean) / sigma
        pit = 0.5 + 0.5 * np.sign(y - mean) * cal.score_cdf(s, band, bucket, mondrian)
        methods[name] = MethodEval(
            name,
            mean,
            mean[:, None] - m * sigma[:, None],
            mean[:, None] + m * sigma[:, None],
            metrics.crps_from_quantiles(y, qf, n_grid),
            pit,
        )

    aci = ACIState.start(cfg.calibration)
    lo, hi = np.empty((len(y), len(levels))), np.empty((len(y), len(levels)))
    level_path = np.empty((len(y), len(levels)))
    days = test["day"].to_numpy()
    _, starts = np.unique(days, return_index=True)
    bounds = [*starts.tolist(), len(days)]
    for k in range(len(starts)):
        sl = slice(bounds[k], bounds[k + 1])
        current = aci.current()
        m = cal.multipliers(band[sl], bucket[sl], levels=current, mondrian=True)
        m = np.where(np.isfinite(m), m, np.nanmax(cal.scores))
        lo[sl] = mean[sl, None] - m * sigma[sl, None]
        hi[sl] = mean[sl, None] + m * sigma[sl, None]
        level_path[sl] = current
        aci.update((y[sl, None] < lo[sl]) | (y[sl, None] > hi[sl]))
    methods["lantern_aci"] = MethodEval(
        "lantern_aci", mean, lo, hi, extra={"level_path": level_path}
    )

    preds = baseline_predictions(fit)
    calib_mask = (t["split"] == "calib").to_numpy()
    train_mask = (t["split"] == "train").to_numpy()
    yall = t["z_bps"].to_numpy(dtype=np.float64)
    for name in ("last_trade", "matrix"):
        p_all = preds[name]
        half = fixed_band(np.abs(yall - p_all)[calib_mask], levels)
        p = p_all[test_mask]
        p = np.where(np.isfinite(p), p, np.nanmedian(yall[calib_mask]))
        methods[name] = MethodEval(name, p, p[:, None] - half, p[:, None] + half)
    gbm_pred, gbm_half = gbm_baseline(fit, preds, train_mask, levels)
    gp, gh = gbm_pred[test_mask], gbm_half[test_mask]
    sd = gh[:, 0] / 1.2815515655446004
    methods["gbm_gaussian"] = MethodEval(
        "gbm_gaussian", gp, gp[:, None] - gh, gp[:, None] + gh, metrics.crps_gaussian(y, gp, sd)
    )

    for name, abl in (ablations or {}).items():
        at = abl.trades
        a_cal = valuation.fit_calibrator(abl, at[at["split"] == "calib"])
        a_test = at[at["split"] == "test"].reset_index(drop=True)
        a_test = test[["trade_id"]].merge(a_test, on="trade_id", how="left")
        a_band, a_bucket = groups(abl, a_test.fillna({"staleness": 9999.0, "rating_pred": 0}))
        am = a_cal.multipliers(a_band, a_bucket, mondrian=True)
        ap = a_test["pred_bps"].to_numpy(dtype=np.float64)
        asg = a_test["sigma"].to_numpy(dtype=np.float64)
        methods[name] = MethodEval(
            name, ap, ap[:, None] - am * asg[:, None], ap[:, None] + am * asg[:, None]
        )

    test["band"] = band
    test["bucket"] = bucket
    return Backtest(fit, test, levels, cal, methods, aci, cal.n)


def price_space(bt: Backtest, name: str) -> dict[str, float]:
    """Price-per-100 errors of a method's point predictions, valued on the curve in force at
    the close before each trade (so overnight curve moves count against every method)."""
    fit, test = bt.fit, bt.test
    m = bt.methods[name]
    ok = np.isfinite(m.pred)
    bond = test["bond"].to_numpy(dtype=np.int64)[ok]
    settle = test["settle"].to_numpy(dtype=np.int64)[ok]
    day = test["day"].to_numpy(dtype=np.int64)[ok]
    batch = engine.prepare(fit.universe.table, bond, settle)
    params = params_asof(fit.history, day - 1)
    zr = zero_rates_multi(params[batch.flow_req], np.maximum(batch.curve_times, 1e-6))
    pred_price = clean_from_spread(batch, zr, m.pred[ok])
    err = metrics.point_errors(test["price"].to_numpy(dtype=np.float64)[ok], pred_price)
    return {f"price_{k}": v for k, v in err.items()}


def summarise(bt: Backtest, truth: pd.DataFrame | None = None) -> dict[str, Any]:
    """JSON-ready summary: accuracy, coverage, CRPS, interval score, by bucket."""
    test = bt.test
    y = test["z_bps"].to_numpy(dtype=np.float64)
    j = bt.headline_index()
    latent = None
    if truth is not None:
        joined = test[["trade_id"]].merge(
            truth[["trade_id", "true_z_bps"]], on="trade_id", how="left"
        )
        latent = joined["true_z_bps"].to_numpy(dtype=np.float64)
    out: dict[str, Any] = {
        "n_test": len(test),
        "n_calibration": bt.calib_n,
        "levels": list(bt.levels),
        "methods": {},
    }
    for name, m in bt.methods.items():
        ok = np.isfinite(m.pred) & np.isfinite(y)
        entry: dict[str, Any] = {"spread": metrics.point_errors(y[ok], m.pred[ok])}
        if latent is not None:
            lok = ok & np.isfinite(latent)
            entry["spread_vs_truth"] = metrics.point_errors(latent[lok], m.pred[lok])
        entry["coverage"] = {
            f"{lv:.2f}": metrics.coverage(y[ok], m.lo[ok, i], m.hi[ok, i]).as_dict()
            for i, lv in enumerate(bt.levels)
        }
        entry["mean_width_bps"] = {
            f"{lv:.2f}": float(np.mean(m.hi[ok, i] - m.lo[ok, i])) for i, lv in enumerate(bt.levels)
        }
        entry["interval_score"] = {
            f"{lv:.2f}": float(np.mean(metrics.interval_score(y[ok], m.lo[ok, i], m.hi[ok, i], lv)))
            for i, lv in enumerate(bt.levels)
        }
        if m.crps is not None:
            entry["crps_bps"] = float(np.mean(m.crps[ok]))
        if m.pit is not None:
            entry["pit_histogram"] = metrics.pit_histogram(m.pit[ok])
        by_band, by_bucket = {}, {}
        for g, label in enumerate(BAND_NAMES):
            sel = ok & (test["band"].to_numpy() == g)
            by_band[label] = {
                **metrics.coverage(y[sel], m.lo[sel, j], m.hi[sel, j]).as_dict(),
                "mae": metrics.point_errors(y[sel], m.pred[sel])["mae"],
                "mean_width_bps": float(np.mean(m.hi[sel, j] - m.lo[sel, j]))
                if sel.any()
                else math.nan,
            }
        names = list(bt.fit.cfg.ratings.buckets)
        for r, label in enumerate(names):
            sel = ok & (test["bucket"].to_numpy() == r)
            by_bucket[label] = {
                **metrics.coverage(y[sel], m.lo[sel, j], m.hi[sel, j]).as_dict(),
                "mae": metrics.point_errors(y[sel], m.pred[sel])["mae"],
            }
        entry["by_staleness"] = by_band
        entry["by_rating"] = by_bucket
        cold = ok & test["cold_start"].to_numpy()
        entry["cold_start"] = {
            **metrics.coverage(y[cold], m.lo[cold, j], m.hi[cold, j]).as_dict(),
            **{f"spread_{k}": v for k, v in metrics.point_errors(y[cold], m.pred[cold]).items()},
        }
        if latent is not None:
            lc = cold & np.isfinite(latent)
            entry["cold_start"]["truth_mae"] = metrics.point_errors(latent[lc], m.pred[lc])["mae"]
        out["methods"][name] = entry
    out["calibration_curve"] = calibration_curve(bt)
    out["aci_level_path"] = _aci_path(bt)
    return out


CURVE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)


def calibration_curve(bt: Backtest) -> dict[str, list[float]]:
    """Empirical coverage of Lantern's intervals at many nominal levels."""
    test = bt.test
    y = test["z_bps"].to_numpy(dtype=np.float64)
    mean = test["pred_bps"].to_numpy(dtype=np.float64)
    sigma = test["sigma"].to_numpy(dtype=np.float64)
    band, bucket = test["band"].to_numpy(), test["bucket"].to_numpy()
    out: dict[str, list[float]] = {"levels": list(CURVE_LEVELS)}
    for name, mondrian in (("static", False), ("mondrian", True)):
        m = bt.calibrator.multipliers(band, bucket, levels=CURVE_LEVELS, mondrian=mondrian)
        out[name] = [
            float(np.mean(np.abs(y - mean) <= m[:, i] * sigma)) for i in range(len(CURVE_LEVELS))
        ]
    return out


def _aci_path(bt: Backtest) -> dict[str, list[Any]]:
    """Daily adaptive level for the headline interval through the test block."""
    path = bt.methods["lantern_aci"].extra["level_path"][:, bt.headline_index()]
    days = bt.test["day"].to_numpy()
    first = np.unique(days, return_index=True)[1]
    return {"day": days[first].tolist(), "level": path[first].tolist()}
